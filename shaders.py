"""Eye-space shaders for Anim8or's OpenGL image and per-pixel viewport lighting.

The OpenGL image interpolates lighting evaluated at the vertices. The viewport shader
lights each fragment using a reflected normal and Anim8or's diffuse Brilliance control.
Both work in display RGB; the engine converts the result for Blender's color management.
"""

import gpu

MAX_LIGHTS = 16
MAX_SHADOW_LAYERS = 8
LIGHT_VEC4S = 10

# std140 layout; only vec4/mat4 members so packing is trivial.
SCENE_TYPEDEF = """
struct An8Scene {
  mat4 shadow_mat[%(layers)d];
  mat4 projection;
  vec4 l_position[%(lights)d];    /* eye space, w 0 directional (GL convention) */
  vec4 l_spot[%(lights)d];        /* eye-space spot direction, w 1 if spot */
  vec4 l_ambient[%(lights)d];     /* rgb */
  vec4 l_diffuse[%(lights)d];     /* rgb, w spot falloff A */
  vec4 l_specular[%(lights)d];    /* rgb, w spot falloff B */
  vec4 l_atten[%(lights)d];       /* constant, linear, quadratic */
  vec4 l_range[%(lights)d];       /* x inner radius, y outer radius, z use radius falloff */
  vec4 l_world_pos[%(lights)d];   /* xyz world position, w type (1 infinite, 2 local, 3 spot) */
  vec4 l_world_dir[%(lights)d];   /* xyz world direction the light shines in */
  vec4 l_shadow[%(lights)d];      /* x first layer or -1, y bias (texels), z soft, w texel size */
  vec4 ambient;                   /* rgb light-model ambient, w light count */
  vec4 fog_color;                 /* rgb, w max amount (0 = off) */
  vec4 fog_range;                 /* x start, y end, z truncate opaque RGB to bytes */
  vec4 camera_pos;                /* xyz world position */
  vec4 camera_dir;                /* xyz world view direction, w vertex lighting */
};
struct An8Material {
  vec4 ambient;   /* rgb coefficient, a texture factor */
  vec4 diffuse;   /* rgb coefficient, a texture factor */
  vec4 specular;  /* rgb coefficient */
  vec4 emissive;  /* rgb coefficient */
  vec4 params;    /* x phong size, y brilliance, z alpha, w texture is premultiplied */
  vec4 flags;     /* x has texture, y encoding (0 data, 1 linear, 2 sRGB byte source), z texture alpha, w lock ambient */
};
""" % {"layers": MAX_SHADOW_LAYERS, "lights": MAX_LIGHTS}

SCENE_FLOATS = 16 * (MAX_SHADOW_LAYERS + 1) + 4 * LIGHT_VEC4S * MAX_LIGHTS + 4 * 5

LIGHT_VECTOR = """
float fixed_light_rsqrt(float x)
{
  // Legacy GL's directional normalization uses a bit estimate and two Newton steps.
  precise float y = uintBitsToFloat(0x5f3759dfu - (floatBitsToUint(x) >> 1u));
  precise float half_x = 0.5 * x;
  y = y * (1.5 - ((half_x * y) * y));
  y = y * (1.5 - ((half_x * y) * y));
  return y;
}

vec3 light_vector(int i, vec3 eye, bool vertex_lighting, out float attenuation)
{
  vec4 position = an8_scene.l_position[i];
  if (position.w == 0.0) {
    attenuation = 1.0;
    if (vertex_lighting) {
      return position.xyz * fixed_light_rsqrt(dot(position.xyz, position.xyz));
    }
    return normalize(position.xyz);
  }
  vec3 delta = position.xyz - eye;
  float dist = length(delta);
  vec3 dir = normalize(delta);
  if (an8_scene.l_spot[i].w < 0.5) {
    vec3 k = an8_scene.l_atten[i].xyz;
    attenuation = 1.0 / (k.x + k.y * dist + k.z * dist * dist);
  }
  else {
    float spotDot = -dot(dir, an8_scene.l_spot[i].xyz);
    attenuation = smoothstep(0.0, 1.0,
                             an8_scene.l_diffuse[i].w * spotDot + an8_scene.l_specular[i].w);
  }
  vec4 fa = an8_scene.l_range[i];
  if (fa.z > 0.5) {
    attenuation *= (fa.y > fa.x) ? clamp((fa.y - dist) / (fa.y - fa.x), 0.0, 1.0)
                                 : float(dist <= fa.y);
  }
  return dir;
}
"""

MAIN_VERT = LIGHT_VECTOR + """
void main()
{
  vec4 world = u_model * vec4(pos, 1.0);
  vP = world.xyz;
  vNw = normalize(transpose(inverse(mat3(u_model))) * nor);
  vec4 eye = u_modelview * vec4(pos, 1.0);
  vN = normalize(transpose(inverse(mat3(u_modelview))) * nor);
  vE = eye.xyz;
  vUV = uv;
  vLightAmbient = an8_scene.ambient.rgb;
  vLightDiffuse = vec3(0.0);
  vLightSpecular = vec3(0.0);
  if (an8_scene.camera_dir.w > 0.5) {
    int count = int(an8_scene.ambient.w + 0.5);
    for (int i = 0; i < count; i++) {
      float attenuation;
      vec3 L = light_vector(i, vE, true, attenuation);
      float ndl = dot(vN, L);
      vLightAmbient += an8_scene.l_ambient[i].rgb * attenuation;
      if (ndl > 0.0) {
        // Fixed-function GL assumes the directional light was normalized exactly.
        float halfLengthSq = 2.0 + 2.0 * L.z;
        float nDotH = 0.0;
        if (halfLengthSq > 0.0) {
          vec3 H = (L + vec3(0.0, 0.0, 1.0)) * inversesqrt(halfLengthSq);
          nDotH = max(dot(vN, H), 0.0);
        }
        float phong = min(an8_mat.params.x, 128.0);
        float specular = (phong == 0.0) ? 1.0 : pow(nDotH, phong);
        vLightDiffuse += an8_scene.l_diffuse[i].rgb * ndl * attenuation;
        vLightSpecular += an8_scene.l_specular[i].rgb * specular * attenuation;
      }
    }
  }
  gl_Position = an8_scene.projection * eye;
}
"""

MAIN_FRAG = LIGHT_VECTOR + """
vec3 linear_to_srgb(vec3 c)
{
  c = max(c, vec3(0.0));
  return mix(c * 12.92, 1.055 * pow(c, vec3(1.0 / 2.4)) - 0.055, step(vec3(0.0031308), c));
}

vec4 display_texel(ivec2 coord, ivec2 size)
{
  vec4 t = texelFetch(image, (coord + size) % size, 0);
  return vec4(linear_to_srgb(t.rgb), t.a);
}

vec4 sample_display_texture(vec2 uv)
{
  vec2 dx = dFdx(uv);
  vec2 dy = dFdy(uv);
  if (an8_mat.flags.y > 1.5) {
    ivec2 size = textureSize(image, 0);
    vec2 pixel_dx = dx * vec2(size);
    vec2 pixel_dy = dy * vec2(size);
    if (max(dot(pixel_dx, pixel_dx), dot(pixel_dy, pixel_dy)) <= 1.0) {
      // Anim8or bilinearly filters the original display-RGB bytes, not linear RGB.
      vec2 texel = fract(uv) * vec2(size) - 0.5;
      ivec2 base = ivec2(floor(texel));
      vec2 w = fract(texel);
      vec4 lo = mix(display_texel(base, size), display_texel(base + ivec2(1, 0), size), w.x);
      vec4 hi = mix(display_texel(base + ivec2(0, 1), size),
                    display_texel(base + ivec2(1, 1), size), w.x);
      return mix(lo, hi, w.y);
    }
  }
  vec4 t = textureGrad(image, uv, dx, dy);
  if (an8_mat.params.w > 0.5 && t.a > 0.0) {
    t.rgb /= t.a;
  }
  if (an8_mat.flags.y > 0.5) {
    t.rgb = linear_to_srgb(t.rgb);
  }
  return t;
}

float shadow_factor(int i, vec3 P, vec3 N)
{
  vec4 sh = an8_scene.l_shadow[i];
  if (sh.x < 0.0) {
    return 1.0;
  }
  int type = int(an8_scene.l_world_pos[i].w + 0.5);
  vec3 lp = an8_scene.l_world_pos[i].xyz;
  vec3 L = (type == 1) ? -an8_scene.l_world_dir[i].xyz : normalize(lp - P);
  float dist = (type == 1) ? 1.0 : distance(P, lp);
  float texel = sh.w * dist;
  /* Normal offset plus a slope-scaled bias keeps surfaces from shadowing themselves. */
  float cos_t = clamp(dot(N, L), 0.0, 1.0);
  float slope = sqrt(1.0 - cos_t * cos_t) / max(cos_t, 0.2);
  vec3 Po = P + N * texel * sh.y;
  int layer = int(sh.x + 0.5);
  if (type == 2) {
    vec3 d = Po - lp;
    vec3 a = abs(d);
    if (a.x >= a.y && a.x >= a.z) {
      layer += (d.x > 0.0) ? 0 : 1;
    }
    else if (a.y >= a.z) {
      layer += (d.y > 0.0) ? 2 : 3;
    }
    else {
      layer += (d.z > 0.0) ? 4 : 5;
    }
  }
  vec4 c = an8_scene.shadow_mat[layer] * vec4(Po, 1.0);
  if (c.w <= 0.0) {
    return 1.0;
  }
  vec2 uv = c.xy / c.w * 0.5 + 0.5;
  if (any(lessThan(uv, vec2(0.0))) || any(greaterThan(uv, vec2(1.0)))) {
    return 1.0;
  }
  float depth = (type == 1) ? dot(Po, an8_scene.l_world_dir[i].xyz) : distance(Po, lp);
  float bias = texel * sh.y * (1.0 + slope);
  vec2 ts = 1.0 / vec2(textureSize(shadow_maps, 0).xy);
  int r = (sh.z > 0.5) ? 1 : 0;
  float lit = 0.0;
  float n = 0.0;
  for (int x = -r; x <= r; x++) {
    for (int y = -r; y <= r; y++) {
      float s = texture(shadow_maps, vec3(uv + vec2(x, y) * ts, float(layer))).r;
      lit += (depth - bias <= s) ? 1.0 : 0.0;
      n += 1.0;
    }
  }
  return lit / n;
}

void viewport_lighting(out vec3 lightAmbient, out vec3 lightDiffuse, out vec3 lightSpecular)
{
  vec3 nNormal = normalize(vN);
  vec3 reflectedNormal = normalize(nNormal * nNormal.z - vec3(0.0, 0.0, 0.5));
  lightAmbient = an8_scene.ambient.rgb;
  lightDiffuse = vec3(0.0);
  lightSpecular = vec3(0.0);
  float brilliance = an8_mat.params.y;
  float phong = an8_mat.params.x;
  vec3 Nw = normalize(vNw);

  int count = int(an8_scene.ambient.w + 0.5);
  for (int i = 0; i < count; i++) {
    float attenuation;
    vec3 dirToLight = light_vector(i, vE, false, attenuation);
    float nDotL = max(0.0, dot(nNormal, dirToLight));
    if (brilliance == 0.0) {
      nDotL = 1.0;
    }
    else if (brilliance != 1.0) {
      nDotL = pow(nDotL, brilliance);
    }
    float rDotL = max(0.0, dot(reflectedNormal, dirToLight));
    float powerFactor = (rDotL > 0.0) ? pow(rDotL, phong) : 0.0;
    float lit = 1.0;
    if (nDotL > 0.0 || powerFactor > 0.0) {
      lit = shadow_factor(i, vP, Nw);
    }
    lightAmbient += an8_scene.l_ambient[i].rgb * attenuation;
    lightDiffuse += an8_scene.l_diffuse[i].rgb * nDotL * attenuation * lit;
    lightSpecular += an8_scene.l_specular[i].rgb * powerFactor * attenuation * lit;
  }
}

void main()
{
  vec3 lightAmbient, lightDiffuse, lightSpecular;
  if (an8_scene.camera_dir.w > 0.5) {
    lightAmbient = vLightAmbient;
    lightDiffuse = vLightDiffuse;
    lightSpecular = vLightSpecular;
  }
  else {
    viewport_lighting(lightAmbient, lightDiffuse, lightSpecular);
  }
  vec3 diffuse = an8_mat.diffuse.rgb;
  vec3 ambient = an8_mat.ambient.rgb;
  float alpha = an8_mat.params.z;
  if (an8_mat.flags.x > 0.5) {
    vec4 t = sample_display_texture(vUV);
    diffuse = t.rgb * an8_mat.diffuse.a;
    if (an8_mat.flags.w > 0.5) {
      ambient = t.rgb * an8_mat.ambient.a;
    }
    if (an8_mat.flags.z > 0.5) {
      alpha *= t.a;
    }
  }
  vec3 col = ambient * lightAmbient + diffuse * lightDiffuse +
             an8_mat.specular.rgb * lightSpecular + an8_mat.emissive.rgb;

  if (an8_scene.fog_color.w > 0.0) {
    float d = dot(vP - an8_scene.camera_pos.xyz, an8_scene.camera_dir.xyz);
    float range = max(an8_scene.fog_range.y - an8_scene.fog_range.x, 1e-6);
    float f = clamp((d - an8_scene.fog_range.x) / range, 0.0, 1.0) * an8_scene.fog_color.w;
    col = mix(col, an8_scene.fog_color.rgb, f);
  }

  col = clamp(col, 0.0, 1.0);
  if (an8_scene.fog_range.z > 0.5 && alpha >= 1.0) {
    // Match the native 8-bit reference instead of letting the framebuffer round up.
    col = floor(col * 255.0 + 0.00001) / 255.0;
  }
  FragColor = vec4(col, alpha);
}
"""

SHADOW_VERT = """
void main()
{
  vec4 world = u_model * vec4(pos, 1.0);
  vW = world.xyz;
  gl_Position = u_lightmat * world;
}
"""

SHADOW_FRAG = """
void main()
{
  /* Infinite lights store depth along their direction, others store distance. */
  vec4 l = an8_light.vector;
  float d = (l.w > 0.5) ? dot(vW, l.xyz) : distance(vW, l.xyz);
  FragColor = vec4(d);
}
"""

BLIT_VERT = """
void main()
{
  vUV = pos * 0.5 + 0.5;
  gl_Position = vec4(pos, 0.0, 1.0);
}
"""

BLIT_FRAG = """
vec3 srgb_to_linear(vec3 c)
{
  return mix(c / 12.92, pow((c + 0.055) / 1.055, vec3(2.4)), step(vec3(0.04045), c));
}

void main()
{
  vec4 c = texture(image, vUV);
  if (u_to_linear > 0.5) {
    vec3 straight = (c.a > 0.0) ? c.rgb / c.a : c.rgb;
    c.rgb = srgb_to_linear(straight) * c.a;
  }
  FragColor = c;
}
"""


def _main_shader():
    info = gpu.types.GPUShaderCreateInfo()
    info.typedef_source(SCENE_TYPEDEF)
    info.uniform_buf(0, "An8Scene", "an8_scene")
    info.uniform_buf(1, "An8Material", "an8_mat")
    info.push_constant('MAT4', "u_model")
    info.push_constant('MAT4', "u_modelview")
    info.sampler(0, 'FLOAT_2D', "image")
    info.sampler(1, 'FLOAT_2D_ARRAY', "shadow_maps")
    info.vertex_in(0, 'VEC3', "pos")
    info.vertex_in(1, 'VEC3', "nor")
    info.vertex_in(2, 'VEC2', "uv")
    iface = gpu.types.GPUStageInterfaceInfo("an8_main_iface")
    iface.smooth('VEC3', "vP")
    iface.smooth('VEC3', "vNw")
    iface.smooth('VEC3', "vN")
    iface.smooth('VEC3', "vE")
    iface.smooth('VEC2', "vUV")
    iface.smooth('VEC3', "vLightAmbient")
    iface.smooth('VEC3', "vLightDiffuse")
    iface.smooth('VEC3', "vLightSpecular")
    info.vertex_out(iface)
    info.fragment_out(0, 'VEC4', "FragColor")
    info.vertex_source(MAIN_VERT)
    info.fragment_source(MAIN_FRAG)
    return gpu.shader.create_from_info(info)


def _shadow_shader():
    info = gpu.types.GPUShaderCreateInfo()
    info.typedef_source("struct An8ShadowLight { vec4 vector; };")
    info.uniform_buf(0, "An8ShadowLight", "an8_light")
    info.push_constant('MAT4', "u_model")
    info.push_constant('MAT4', "u_lightmat")
    info.vertex_in(0, 'VEC3', "pos")
    iface = gpu.types.GPUStageInterfaceInfo("an8_shadow_iface")
    iface.smooth('VEC3', "vW")
    info.vertex_out(iface)
    info.fragment_out(0, 'VEC4', "FragColor")
    info.vertex_source(SHADOW_VERT)
    info.fragment_source(SHADOW_FRAG)
    return gpu.shader.create_from_info(info)


def _blit_shader():
    info = gpu.types.GPUShaderCreateInfo()
    info.push_constant('FLOAT', "u_to_linear")
    info.sampler(0, 'FLOAT_2D', "image")
    info.vertex_in(0, 'VEC2', "pos")
    iface = gpu.types.GPUStageInterfaceInfo("an8_blit_iface")
    iface.smooth('VEC2', "vUV")
    info.vertex_out(iface)
    info.fragment_out(0, 'VEC4', "FragColor")
    info.vertex_source(BLIT_VERT)
    info.fragment_source(BLIT_FRAG)
    return gpu.shader.create_from_info(info)


class Shaders:
    """Shaders for one GPU context (viewport or final render)."""

    def __init__(self):
        self.main = _main_shader()
        self.shadow = _shadow_shader()
        self.blit = _blit_shader()
