/*
 * Metal luxel baker (macOS / Apple Silicon).
 * Falls back to the CPU baker in gl_dynlight.c when unavailable.
 */
#ifndef GL_DYNLIGHT_GPU_H
#define GL_DYNLIGHT_GPU_H

#include "../game/q_shared.h"

qboolean	DL_GPU_Init(void);
void		DL_GPU_Shutdown(void);
qboolean	DL_GPU_Active(void);
void		DL_GPU_InvalidateWorld(void);

/* Rebuild triangle BVH from r_worldmodel when needed. */
qboolean	DL_GPU_EnsureWorld(void);

/*
 * Fullscreen path-trace into tightly packed RGB floats (w*h*3) and optional
 * eye-space Z (w*h). Returns false to fall back to CPU.
 */
qboolean	DL_GPU_PathTrace(int w, int h, float tanx, float tany,
	const float origin[3], const float forward[3], const float left[3], const float up[3],
	float skylight, float lightscale, int bounces, int spp, unsigned seed,
	float *outRGB, float *outZ, qboolean with_entities);

/*
 * Bake lighting for luxels. posNormal is count*6 (pos.xyz, n.xyz).
 * outRGB is count*3 in lightmap blocklight scale (pre-modulate style).
 */
qboolean	DL_GPU_BakeLuxels(int count, const float *posNormal,
	float skylight, float lightscale, float modulate, int spp, unsigned seed,
	float *outRGB);

/* Alias entities injected into the last PathTrace BVH (weapon/monsters/items). */
void		DL_GPU_GetFrameEntStats(int *outEnts, int *outTris);

#endif
