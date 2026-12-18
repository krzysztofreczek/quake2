/*
 * Metal compute path tracer for Quake II (Apple Silicon).
 *
 * Builds a triangle BVH from the BSP, traces on the GPU, and returns
 * RGB (and optional Z) for path-trace blit or luxel lightmap bake.
 */
#import <Metal/Metal.h>
#import <Foundation/Foundation.h>

extern "C" {
#include "gl_local.h"
#include "gl_dynlight_gpu.h"
}

#include <stdlib.h>
#include <string.h>
#include <math.h>

#define DLG_MAX_TRIS		200000
#define DLG_MAX_NODES		400000
#define DLG_MAX_LIGHTS		384
#define DLG_LEAF_TRIS		4
#define DLG_MAX_DIST		16384.0f
#define DLG_MAX_ENT_TRIS	48000
#define DLG_ENT_MAX_DIST	2400.0f
#ifndef RF_SHELL_MASK
#define RF_SHELL_MASK (RF_SHELL_HALF_DAM | RF_SHELL_GREEN | RF_SHELL_RED | RF_SHELL_BLUE | RF_SHELL_DOUBLE)
#endif

typedef struct {
	float	v0[4];
	float	v1[4];
	float	v2[4];
	float	n[4];		/* xyz + flags (sky=1, light=2) */
	float	albedo[4];	/* rgb + emit scale */
} dlg_tri_t;

typedef struct {
	float	bmin[4];
	float	bmax[4];
	int		left;		/* child index, or -1 for leaf */
	int		right;		/* child index, or first tri */
	int		count;		/* leaf triangle count */
	int		pad;
} dlg_node_t;

typedef struct {
	float	center[4];
	float	emit[4];	/* rgb + area */
} dlg_light_t;

typedef struct {
	float	origin[4];
	float	forward[4];
	float	left[4];
	float	up[4];
	float	tanx, tany, skylight, lightscale;
	float	skyTint[4];
	float	sunDir[4];
	int		width, height, bounces, numLights;
	unsigned	seed;
	int		numNodes, numTris;
	float	modulate;
	int		spp;
} dlg_uniforms_t;

static id<MTLDevice>			dlg_device;
static id<MTLCommandQueue>		dlg_queue;
static id<MTLLibrary>			dlg_lib;
static id<MTLComputePipelineState> dlg_pipe_path;
static id<MTLComputePipelineState> dlg_pipe_luxel;
static id<MTLBuffer>			dlg_triBuf;
static id<MTLBuffer>			dlg_nodeBuf;
static id<MTLBuffer>			dlg_lightBuf;
static id<MTLBuffer>			dlg_outBuf;
static id<MTLBuffer>			dlg_zBuf;
static id<MTLBuffer>			dlg_uniformBuf;
static id<MTLBuffer>			dlg_luxelInBuf;
static id<MTLBuffer>			dlg_luxelOutBuf;

static dlg_tri_t	*dlg_tris;
static dlg_node_t	*dlg_nodes;
static int			dlg_num_tris;
static int			dlg_num_nodes;
static dlg_tri_t	*dlg_world_tris;	/* cached world-only tris (post-compact) */
static int			dlg_world_num_tris;
static dlg_light_t	dlg_lights[DLG_MAX_LIGHTS];
static int			dlg_num_lights;
static const void	*dlg_world_key;
static qboolean		dlg_ready;
static size_t		dlg_out_cap;
static size_t		dlg_luxel_cap;
static int			dlg_frame_ents;
static int			dlg_frame_ent_tris;
static qboolean		dlg_bufs_world_only; /* GPU tri/node bufs match world cache */

/* ---- embedded Metal Shading Language ---------------------------------- */

static NSString *DLG_ShaderSource(void)
{
	return @R"MSL(
#include <metal_stdlib>
using namespace metal;

struct Tri {
	float4 v0;
	float4 v1;
	float4 v2;
	float4 n;      // xyz normal, w flags (1=sky, 2=light)
	float4 albedo; // rgb, w emit
};

struct Node {
	float4 bmin;
	float4 bmax;
	int left;
	int right;
	int count;
	int pad;
};

struct Light {
	float4 center;
	float4 emit; // rgb, w area
};

struct Uniforms {
	float4 origin;
	float4 forward;
	float4 left;
	float4 up;
	float tanx, tany, skylight, lightscale;
	float4 skyTint;
	float4 sunDir;
	int width, height, bounces, numLights;
	uint seed;
	int numNodes, numTris;
	float modulate;
	int spp;
};

static inline uint wang(uint x)
{
	x ^= x << 13;
	x ^= x >> 17;
	x ^= x << 5;
	return x ? x : 0xA341316Cu;
}

static inline float frand(thread uint &s)
{
	s = wang(s);
	return (s & 0xFFFFFF) / 16777216.0f;
}

static inline float3 skyColor(float3 dir, constant Uniforms &u)
{
	float3 c = u.skyTint.xyz;
	float sun = max(dot(dir, u.sunDir.xyz), 0.0f);
	sun = sun * sun;
	sun = sun * sun;
	sun = sun * sun;
	c += float3(4.5f, 3.6f, 2.4f) * sun;
	return c;
}

static inline bool rayAABB(float3 o, float3 d, float tmin, float tmax, float3 bmin, float3 bmax)
{
	for (int i = 0; i < 3; i++) {
		float inv = 1.0f / (fabs(d[i]) < 1e-8f ? (d[i] >= 0.0f ? 1e-8f : -1e-8f) : d[i]);
		float t0 = (bmin[i] - o[i]) * inv;
		float t1 = (bmax[i] - o[i]) * inv;
		if (inv < 0.0f) { float tmp = t0; t0 = t1; t1 = tmp; }
		tmin = max(tmin, t0);
		tmax = min(tmax, t1);
		if (tmax < tmin)
			return false;
	}
	return true;
}

struct Hit {
	bool hit;
	bool sky;
	float t;
	float3 pos;
	float3 n;
	float3 albedo;
	float emit;
};

static Hit intersectTri(const Tri t, float3 o, float3 d, float tmin, float tmax)
{
	Hit h;
	h.hit = false;
	h.sky = false;
	h.t = tmax;
	h.emit = 0.0f;
	float3 e1 = t.v1.xyz - t.v0.xyz;
	float3 e2 = t.v2.xyz - t.v0.xyz;
	float3 p = cross(d, e2);
	float det = dot(e1, p);
	if (fabs(det) < 1e-8f)
		return h;
	float inv = 1.0f / det;
	float3 s = o - t.v0.xyz;
	float u = dot(s, p) * inv;
	if (u < 0.0f || u > 1.0f)
		return h;
	float3 q = cross(s, e1);
	float v = dot(d, q) * inv;
	if (v < 0.0f || u + v > 1.0f)
		return h;
	float tt = dot(e2, q) * inv;
	if (tt < tmin || tt > tmax)
		return h;
	h.hit = true;
	h.t = tt;
	h.pos = o + d * tt;
	h.n = normalize(t.n.xyz);
	if (dot(h.n, d) > 0.0f)
		h.n = -h.n;
	h.albedo = t.albedo.xyz;
	h.emit = t.albedo.w;
	h.sky = ((int)t.n.w & 1) != 0;
	return h;
}

static Hit trace(float3 o, float3 d, float tmin, float tmax,
	device const Tri *tris, device const Node *nodes, int numNodes)
{
	Hit best;
	best.hit = false;
	best.sky = false;
	best.t = tmax;
	best.emit = 0.0f;
	best.albedo = float3(0.0f);
	best.n = float3(0.0f, 0.0f, 1.0f);
	best.pos = o;

	if (numNodes < 1)
		return best;

	int stack[64];
	int sp = 0;
	stack[sp++] = 0;

	while (sp > 0) {
		int idx = stack[--sp];
		Node node = nodes[idx];
		float nearest = best.hit ? best.t : tmax;
		if (!rayAABB(o, d, tmin, nearest, node.bmin.xyz, node.bmax.xyz))
			continue;
		if (node.left < 0) {
			int first = node.right;
			int count = node.count;
			for (int i = 0; i < count; i++) {
				Hit h = intersectTri(tris[first + i], o, d, tmin, nearest);
				if (h.hit) {
					best = h;
					nearest = h.t;
				}
			}
		} else {
			if (sp < 62) {
				stack[sp++] = node.right;
				stack[sp++] = node.left;
			}
		}
	}
	return best;
}

static bool occluded(float3 o, float3 d, float tmax,
	device const Tri *tris, device const Node *nodes, int numNodes)
{
	Hit h = trace(o, d, 0.05f, tmax - 0.1f, tris, nodes, numNodes);
	return h.hit && !h.sky;
}

static float3 clampFirefly(float3 c, float lim)
{
	float m = max(c.x, max(c.y, c.z));
	if (m > lim)
		c *= lim / m;
	return c;
}

static float3 nee(Hit hit, thread uint &rng, device const Light *lights, int numLights,
	device const Tri *tris, device const Node *nodes, int numNodes)
{
	if (numLights < 1)
		return float3(0.0f);
	int li = (int)(frand(rng) * (float)numLights) % numLights;
	Light L = lights[li];
	float3 toL = L.center.xyz - hit.pos;
	float dist = length(toL);
	if (dist < 2.0f)
		return float3(0.0f);
	toL /= dist;
	float ndotl = dot(hit.n, toL);
	if (ndotl <= 0.0f)
		return float3(0.0f);
	float3 origin = hit.pos + hit.n * 0.15f;
	if (occluded(origin, toL, dist, tris, nodes, numNodes))
		return float3(0.0f);
	float pdf = 1.0f / (float)numLights;
	float att = (ndotl * min(L.emit.w, 4000.0f)) / (dist * dist * pdf);
	att *= 0.35f;
	return clampFirefly(L.emit.xyz * att, 8.0f);
}

static float3 skyNee(Hit hit, thread uint &rng, constant Uniforms &u,
	device const Tri *tris, device const Node *nodes, int numNodes)
{
	float3 outc = float3(0.0f);
	float gain = u.skylight;
	if (gain < 0.01f)
		return outc;
	float3 origin = hit.pos + hit.n * 0.2f;
	/* Stable directions: sun + straight up + a few soft cones */
	float3 dirs[6];
	dirs[0] = u.sunDir.xyz;
	dirs[1] = float3(0.0f, 0.0f, 1.0f);
	dirs[2] = normalize(u.sunDir.xyz + float3(0.08f, 0.0f, 0.0f));
	dirs[3] = normalize(u.sunDir.xyz + float3(-0.06f, 0.05f, 0.0f));
	dirs[4] = normalize(float3(frand(rng) - 0.5f, frand(rng) - 0.5f, 0.85f));
	dirs[5] = normalize(float3(frand(rng) - 0.5f, frand(rng) - 0.5f, 0.7f));
	float wsum = 0.0f;
	for (int i = 0; i < 6; i++) {
		float3 dir = normalize(dirs[i]);
		float ndotl = dot(hit.n, dir);
		if (ndotl <= 0.02f)
			continue;
		float w = (i < 2) ? 2.0f : 1.0f;
		wsum += w * ndotl;
		Hit h = trace(origin, dir, 0.05f, 16384.0f, tris, nodes, u.numNodes);
		if (!h.hit || h.sky)
			outc += skyColor(dir, u) * (ndotl * gain * w * 0.55f);
	}
	(void)wsum;
	return clampFirefly(outc, 12.0f);
}

static float3 shade(Hit hit, float3 rayDir, thread uint &rng, constant Uniforms &u,
	device const Tri *tris, device const Node *nodes, device const Light *lights)
{
	if (hit.sky)
		return skyColor(rayDir, u);

	float3 lighting = float3(0.08f, 0.08f, 0.09f);
	lighting += nee(hit, rng, lights, u.numLights, tris, nodes, u.numNodes);
	lighting += nee(hit, rng, lights, u.numLights, tris, nodes, u.numNodes);
	lighting *= 0.5f;
	lighting += skyNee(hit, rng, u, tris, nodes, u.numNodes);
	if (hit.emit > 0.0f)
		lighting += clampFirefly(hit.albedo * min(hit.emit, 4.0f), 6.0f);

	if (u.bounces > 0) {
		float3 t = fabs(hit.n.z) < 0.9f ? float3(hit.n.y, -hit.n.x, 0.0f) : float3(0.0f, hit.n.z, -hit.n.y);
		t = normalize(t);
		float3 b = cross(hit.n, t);
		float r1 = frand(rng), r2 = frand(rng);
		float r = sqrt(r1);
		float phi = 6.2831853f * r2;
		float3 dir = normalize(t * (r * cos(phi)) + b * (r * sin(phi)) + hit.n * sqrt(1.0f - r1));
		float3 origin = hit.pos + hit.n * 0.15f;
		Hit h2 = trace(origin, dir, 0.05f, 16384.0f, tris, nodes, u.numNodes);
		if (!h2.hit || h2.sky)
			lighting += skyColor(dir, u) * 0.55f;
		else {
			float3 l2 = float3(0.06f) + nee(h2, rng, lights, u.numLights, tris, nodes, u.numNodes) * 0.5f;
			l2 += skyNee(h2, rng, u, tris, nodes, u.numNodes) * 0.45f;
			lighting += clampFirefly(h2.albedo * l2, 4.0f) * 0.55f;
		}
	}
	return clampFirefly(hit.albedo * lighting * u.lightscale, 16.0f);
}

kernel void path_trace(
	device const Tri *tris [[buffer(0)]],
	device const Node *nodes [[buffer(1)]],
	device const Light *lights [[buffer(2)]],
	device float *outRGB [[buffer(3)]],
	device float *outZ [[buffer(4)]],
	constant Uniforms &u [[buffer(5)]],
	uint2 gid [[thread_position_in_grid]])
{
	if ((int)gid.x >= u.width || (int)gid.y >= u.height)
		return;
	uint rng = u.seed ^ (gid.x * 73856093u) ^ (gid.y * 19349663u) ^ 0x9e3779b9u;
	int spp = u.spp;
	if (spp < 1) spp = 1;
	if (spp > 16) spp = 16;

	float3 accum = float3(0.0f);
	float z = 4096.0f;
	float3 origin = u.origin.xyz;
	for (int s = 0; s < spp; s++) {
		float nx = (2.0f * ((float)gid.x + frand(rng)) / (float)u.width - 1.0f) * u.tanx;
		float ny = (1.0f - 2.0f * ((float)gid.y + frand(rng)) / (float)u.height) * u.tany;
		float3 dir = normalize(u.forward.xyz - u.left.xyz * nx + u.up.xyz * ny);
		Hit hit = trace(origin, dir, 0.0f, 16384.0f, tris, nodes, u.numNodes);
		float3 color;
		if (!hit.hit) {
			color = skyColor(dir, u);
		} else {
			if (s == 0) {
				float3 delta = hit.pos - origin;
				float ze = dot(delta, u.forward.xyz);
				if (ze > 4.0f)
					z = ze;
			}
			color = shade(hit, dir, rng, u, tris, nodes, lights);
		}
		accum += color;
	}
	accum /= (float)spp;
	int idx = ((int)gid.y * u.width + (int)gid.x) * 3;
	outRGB[idx + 0] = accum.x;
	outRGB[idx + 1] = accum.y;
	outRGB[idx + 2] = accum.z;
	outZ[(int)gid.y * u.width + (int)gid.x] = z;
}

kernel void bake_luxels(
	device const Tri *tris [[buffer(0)]],
	device const Node *nodes [[buffer(1)]],
	device const Light *lights [[buffer(2)]],
	device const float *posNormal [[buffer(3)]],
	device float *outRGB [[buffer(4)]],
	constant Uniforms &u [[buffer(5)]],
	uint gid [[thread_position_in_grid]])
{
	if ((int)gid >= u.width) /* width == luxel count */
		return;
	uint rng = u.seed ^ (gid * 747796405u) ^ 0x9e3779b9u;
	float3 pos = float3(posNormal[gid * 6 + 0], posNormal[gid * 6 + 1], posNormal[gid * 6 + 2]);
	float3 n = normalize(float3(posNormal[gid * 6 + 3], posNormal[gid * 6 + 4], posNormal[gid * 6 + 5]));
	Hit hit;
	hit.hit = true;
	hit.sky = false;
	hit.t = 0.0f;
	hit.pos = pos;
	hit.n = n;
	hit.albedo = float3(1.0f);
	hit.emit = 0.0f;

	int spp = u.spp;
	if (spp < 1) spp = 1;
	if (spp > 16) spp = 16;
	float3 lighting = float3(0.0f);
	for (int s = 0; s < spp; s++) {
		float3 L = float3(0.06f);
		L += nee(hit, rng, lights, u.numLights, tris, nodes, u.numNodes);
		L += skyNee(hit, rng, u, tris, nodes, u.numNodes);
		lighting += L;
	}
	lighting /= (float)spp;

	float scale = 48.0f * u.modulate * u.lightscale;
	lighting = clampFirefly(lighting * scale, 400.0f);
	outRGB[gid * 3 + 0] = lighting.x;
	outRGB[gid * 3 + 1] = lighting.y;
	outRGB[gid * 3 + 2] = lighting.z;
}
)MSL";
}

/* ---- BVH build -------------------------------------------------------- */

static void DLG_TriBounds(const dlg_tri_t *t, float bmin[3], float bmax[3])
{
	int i;
	for (i = 0; i < 3; i++) {
		bmin[i] = t->v0[i];
		if (t->v1[i] < bmin[i]) bmin[i] = t->v1[i];
		if (t->v2[i] < bmin[i]) bmin[i] = t->v2[i];
		bmax[i] = t->v0[i];
		if (t->v1[i] > bmax[i]) bmax[i] = t->v1[i];
		if (t->v2[i] > bmax[i]) bmax[i] = t->v2[i];
	}
}

static void DLG_Expand(float bmin[3], float bmax[3], const float p[3])
{
	int i;
	for (i = 0; i < 3; i++) {
		if (p[i] < bmin[i]) bmin[i] = p[i];
		if (p[i] > bmax[i]) bmax[i] = p[i];
	}
}

static int DLG_BuildNode(int *order, int start, int count)
{
	int node = dlg_num_nodes++;
	dlg_node_t *n;
	float bmin[3], bmax[3];
	int i, axis, mid;
	float extent[3];

	if (dlg_num_nodes > DLG_MAX_NODES)
		return 0;

	n = &dlg_nodes[node];
	bmin[0] = bmin[1] = bmin[2] = 1e30f;
	bmax[0] = bmax[1] = bmax[2] = -1e30f;
	for (i = 0; i < count; i++) {
		float tbmin[3], tbmax[3];
		DLG_TriBounds(&dlg_tris[order[start + i]], tbmin, tbmax);
		DLG_Expand(bmin, bmax, tbmin);
		DLG_Expand(bmin, bmax, tbmax);
	}
	n->bmin[0] = bmin[0]; n->bmin[1] = bmin[1]; n->bmin[2] = bmin[2]; n->bmin[3] = 0;
	n->bmax[0] = bmax[0]; n->bmax[1] = bmax[1]; n->bmax[2] = bmax[2]; n->bmax[3] = 0;

	if (count <= DLG_LEAF_TRIS) {
		/* pack leaf tris contiguously by swapping into place via order */
		n->left = -1;
		n->right = order[start]; /* will fix after compact - store start in order space */
		n->count = count;
		/* For leaves we need contiguous tris. Compact by rewriting order region
		 * into a contiguous range at the end... Simpler: store indices in a
		 * side array. Easiest fix: make leaf store first index into a remapped
		 * contiguous triangle array built after BVH.
		 * Here: temporarily store start/count into order[]; remapped later.
		 */
		n->right = start; /* index into order[] */
		return node;
	}

	extent[0] = bmax[0] - bmin[0];
	extent[1] = bmax[1] - bmin[1];
	extent[2] = bmax[2] - bmin[2];
	axis = 0;
	if (extent[1] > extent[axis]) axis = 1;
	if (extent[2] > extent[axis]) axis = 2;

	/* partition by centroid */
	{
		int left = start, right = start + count - 1;
		float pivot = 0.5f * (bmin[axis] + bmax[axis]);
		while (left <= right) {
			float c, tbmin[3], tbmax[3];
			DLG_TriBounds(&dlg_tris[order[left]], tbmin, tbmax);
			c = 0.5f * (tbmin[axis] + tbmax[axis]);
			if (c < pivot)
				left++;
			else {
				int tmp = order[left];
				order[left] = order[right];
				order[right] = tmp;
				right--;
			}
		}
		mid = left - start;
		if (mid < 1) mid = 1;
		if (mid >= count) mid = count - 1;
	}

	n->left = DLG_BuildNode(order, start, mid);
	n->right = DLG_BuildNode(order, start + mid, count - mid);
	n->count = 0;
	return node;
}

static qboolean DLG_CompactLeaves(int *order)
{
	/* Rebuild triangle array so each leaf references a contiguous block. */
	dlg_tri_t *packed;
	int *newFirst;
	int i, npacked = 0;

	packed = (dlg_tri_t *)malloc(sizeof(dlg_tri_t) * (size_t)dlg_num_tris);
	newFirst = (int *)malloc(sizeof(int) * (size_t)dlg_num_nodes);
	if (!packed || !newFirst) {
		free(packed);
		free(newFirst);
		return false;
	}

	for (i = 0; i < dlg_num_nodes; i++) {
		dlg_node_t *n = &dlg_nodes[i];
		if (n->left >= 0)
			continue;
		{
			int start = n->right;
			int count = n->count;
			int j;
			newFirst[i] = npacked;
			for (j = 0; j < count; j++)
				packed[npacked++] = dlg_tris[order[start + j]];
			n->right = newFirst[i];
		}
	}
	memcpy(dlg_tris, packed, sizeof(dlg_tri_t) * (size_t)npacked);
	dlg_num_tris = npacked;
	free(packed);
	free(newFirst);
	return true;
}

static void DLG_CollectLights(void)
{
	int i;

	dlg_num_lights = 0;
	if (!r_worldmodel)
		return;
	for (i = 0; i < r_worldmodel->numsurfaces && dlg_num_lights < DLG_MAX_LIGHTS; i++) {
		msurface_t *s = r_worldmodel->surfaces + i;
		glpoly_t *poly;
		float area = 0.0f;
		vec3_t center, emit;
		int n, k;
		const float *v0;

		if (!s->texinfo || !s->polys)
			continue;
		if (!(s->texinfo->flags & SURF_LIGHT) || s->texinfo->value <= 0)
			continue;
		poly = s->polys;
		if (poly->numverts < 3)
			continue;
		v0 = poly->verts[0];
		n = poly->numverts;
		center[0] = center[1] = center[2] = 0.0f;
		for (k = 0; k < n; k++) {
			const float *v = v0 + k * VERTEXSIZE;
			center[0] += v[0]; center[1] += v[1]; center[2] += v[2];
		}
		center[0] /= n; center[1] /= n; center[2] /= n;
		for (k = 1; k + 1 < n; k++) {
			const float *a = v0, *b = v0 + k * VERTEXSIZE, *c = v0 + (k + 1) * VERTEXSIZE;
			vec3_t e1, e2, cr;
			e1[0] = b[0]-a[0]; e1[1] = b[1]-a[1]; e1[2] = b[2]-a[2];
			e2[0] = c[0]-a[0]; e2[1] = c[1]-a[1]; e2[2] = c[2]-a[2];
			cr[0] = e1[1]*e2[2]-e1[2]*e2[1];
			cr[1] = e1[2]*e2[0]-e1[0]*e2[2];
			cr[2] = e1[0]*e2[1]-e1[1]*e2[0];
			area += 0.5f * (float)sqrt(cr[0]*cr[0]+cr[1]*cr[1]+cr[2]*cr[2]);
		}
		if (area < 1.0f)
			area = 1.0f;
		{
			float scale = s->texinfo->value * 0.008f;
			image_t *img = s->texinfo->image;
			if (img && img->pixels) {
				emit[0] = img->pixels[0] * ONEDIV255 * scale;
				emit[1] = img->pixels[1] * ONEDIV255 * scale;
				emit[2] = img->pixels[2] * ONEDIV255 * scale;
			} else {
				emit[0] = emit[1] = emit[2] = scale;
			}
		}
		dlg_lights[dlg_num_lights].center[0] = center[0];
		dlg_lights[dlg_num_lights].center[1] = center[1];
		dlg_lights[dlg_num_lights].center[2] = center[2];
		dlg_lights[dlg_num_lights].center[3] = 0;
		dlg_lights[dlg_num_lights].emit[0] = emit[0];
		dlg_lights[dlg_num_lights].emit[1] = emit[1];
		dlg_lights[dlg_num_lights].emit[2] = emit[2];
		dlg_lights[dlg_num_lights].emit[3] = area;
		dlg_num_lights++;
	}
}

static void DLG_AddSurfaceTris(msurface_t *surf)
{
	glpoly_t *poly = surf->polys;
	const float *v0;
	vec3_t n, albedo;
	float emit = 0.0f;
	float flags = 0.0f;
	int i, nv;
	image_t *img;

	if (!poly || poly->numverts < 3 || !surf->texinfo)
		return;
	if (surf->texinfo->flags & SURF_NODRAW)
		return;

	if (surf->flags & SURF_PLANEBACK) {
		n[0] = -surf->plane->normal[0];
		n[1] = -surf->plane->normal[1];
		n[2] = -surf->plane->normal[2];
	} else {
		n[0] = surf->plane->normal[0];
		n[1] = surf->plane->normal[1];
		n[2] = surf->plane->normal[2];
	}

	if (surf->texinfo->flags & SURF_SKY)
		flags = 1.0f;
	if (surf->texinfo->flags & SURF_LIGHT) {
		flags += 2.0f;
		emit = surf->texinfo->value * 0.008f;
		if (emit < 1.0f) emit = 1.0f;
	}

	albedo[0] = albedo[1] = albedo[2] = 0.55f;
	img = surf->texinfo->image;
	if (img && img->pixels && img->width > 0 && img->height > 0) {
		int x = img->width / 2, y = img->height / 2;
		const byte *p = img->pixels + (y * img->width + x) * 3;
		albedo[0] = p[0] * ONEDIV255;
		albedo[1] = p[1] * ONEDIV255;
		albedo[2] = p[2] * ONEDIV255;
	}

	v0 = poly->verts[0];
	nv = poly->numverts;
	for (i = 1; i + 1 < nv && dlg_num_tris < DLG_MAX_TRIS; i++) {
		const float *a = v0;
		const float *b = v0 + i * VERTEXSIZE;
		const float *c = v0 + (i + 1) * VERTEXSIZE;
		dlg_tri_t *t = &dlg_tris[dlg_num_tris++];
		t->v0[0] = a[0]; t->v0[1] = a[1]; t->v0[2] = a[2]; t->v0[3] = 0;
		t->v1[0] = b[0]; t->v1[1] = b[1]; t->v1[2] = b[2]; t->v1[3] = 0;
		t->v2[0] = c[0]; t->v2[1] = c[1]; t->v2[2] = c[2]; t->v2[3] = 0;
		t->n[0] = n[0]; t->n[1] = n[1]; t->n[2] = n[2]; t->n[3] = flags;
		t->albedo[0] = albedo[0]; t->albedo[1] = albedo[1]; t->albedo[2] = albedo[2]; t->albedo[3] = emit;
	}
}

static void DLG_AvgSkinAlbedo(image_t *image, float out[3])
{
	int i, n;
	double r = 0, g = 0, b = 0;
	const byte *p;

	out[0] = 0.55f; out[1] = 0.45f; out[2] = 0.35f;
	if (!image || !image->pixels || image->width < 1 || image->height < 1)
		return;
	n = image->width * image->height;
	if (n > 4096)
		n = 4096;
	p = image->pixels;
	for (i = 0; i < n; i++, p += 3) {
		r += p[0];
		g += p[1];
		b += p[2];
	}
	out[0] = (float)(r / (n * 255.0));
	out[1] = (float)(g / (n * 255.0));
	out[2] = (float)(b / (n * 255.0));
}

static void DLG_LocalToWorld(const float *origin, const vec3_t *axis,
	const float local[3], float out[3])
{
	out[0] = origin[0] + axis[0][0] * local[0] + axis[1][0] * local[1] + axis[2][0] * local[2];
	out[1] = origin[1] + axis[0][1] * local[0] + axis[1][1] * local[1] + axis[2][1] * local[2];
	out[2] = origin[2] + axis[0][2] * local[0] + axis[1][2] * local[1] + axis[2][2] * local[2];
}

/* Match R_DrawAliasModel's roll/pitch axis tweak (needed for view weapon). */
static void DLG_EntityAxis(const entity_t *ent, vec3_t tAxis[3])
{
	float sy, cy, sr;

	VectorCopy(ent->axis[0], tAxis[0]);
	VectorCopy(ent->axis[1], tAxis[1]);
	VectorCopy(ent->axis[2], tAxis[2]);

	Q_sincos(DEG2RAD(ent->angles[YAW]), &sy, &cy);
	sr = (float)sin(DEG2RAD(-ent->angles[ROLL])) * 2.0f;
	tAxis[2][0] = ent->axis[2][0] + sr * sy;
	tAxis[2][1] = ent->axis[2][1] - sr * cy;
	tAxis[2][2] = ent->axis[2][2];
	sr = (float)sin(DEG2RAD(ent->angles[PITCH])) * sr;
	tAxis[1][0] = ent->axis[1][0] + sr * cy;
	tAxis[1][1] = ent->axis[1][1] + sr * sy;
	tAxis[1][2] = -ent->axis[1][2];
}

/*
 * Emit world-space MD2/MD3 tris for one alias entity (weapon, monster, item, barrel).
 * Uses the same frame lerp as R_DrawAliasModel, without GL matrix state.
 */
static void DLG_AddAliasEntity(entity_t *ent)
{
	model_t *model;
	aliasModel_t *alias;
	aliasMesh_t *mesh, *lastMesh;
	aliasFrame_t *frame, *oldframe;
	vec3_t move, newScale, oldScale, delta, albedo, tAxis[3];
	float backlerp, frontlerp, emit;
	int newframeIdx, oldframeIdx;
	image_t *skin;
	int added = 0;
	qboolean is_weapon;

	if (!ent)
		return;

	is_weapon = (ent->flags & RF_WEAPONMODEL) ? true : false;
	if (!is_weapon) {
		vec3_t d;
		VectorSubtract(ent->origin, r_origin, d);
		if (VectorLength(d) > DLG_ENT_MAX_DIST)
			return;
	}

	model = (model_t *)ent->model;
	if (!model || model->type != mod_alias || !model->aliasModel)
		return;
	alias = model->aliasModel;
	if (!alias->numFrames || !alias->frames || alias->numMeshes < 1)
		return;

	if (is_weapon && r_lefthand && r_lefthand->integer == 2)
		return;

	newframeIdx = ent->frame;
	if ((unsigned)newframeIdx >= (unsigned)alias->numFrames)
		newframeIdx = 0;
	oldframeIdx = ent->oldframe;
	if ((unsigned)oldframeIdx >= (unsigned)alias->numFrames)
		oldframeIdx = 0;

	frame = alias->frames + newframeIdx;
	oldframe = alias->frames + oldframeIdx;

	backlerp = ent->backlerp;
	if (backlerp < 0.0f) backlerp = 0.0f;
	if (backlerp > 1.0f) backlerp = 1.0f;
	frontlerp = 1.0f - backlerp;

	DLG_EntityAxis(ent, tAxis);

	VectorSubtract(ent->oldorigin, ent->origin, delta);
	move[0] = DotProduct(ent->axis[0], delta) + oldframe->translate[0];
	move[1] = DotProduct(ent->axis[1], delta) + oldframe->translate[1];
	move[2] = DotProduct(ent->axis[2], delta) + oldframe->translate[2];
	move[0] = backlerp * move[0] + frontlerp * frame->translate[0];
	move[1] = backlerp * move[1] + frontlerp * frame->translate[1];
	move[2] = backlerp * move[2] + frontlerp * frame->translate[2];

	if (newframeIdx == oldframeIdx)
		VectorCopy(frame->scale, newScale);
	else
		VectorScale(frame->scale, frontlerp, newScale);
	VectorScale(oldframe->scale, backlerp, oldScale);

	skin = ent->skin;
	if (!skin) {
		if ((unsigned)ent->skinnum < (unsigned)alias->meshes[0].numSkins)
			skin = alias->meshes[0].skins[ent->skinnum].image;
		if (!skin && alias->meshes[0].numSkins)
			skin = alias->meshes[0].skins[0].image;
	}
	DLG_AvgSkinAlbedo(skin, albedo);
	/* Skins often have no CPU pixels — keep entities readable in the path blit. */
	if (albedo[0] + albedo[1] + albedo[2] < 0.35f) {
		albedo[0] = 0.70f; albedo[1] = 0.62f; albedo[2] = 0.50f;
	} else {
		albedo[0] = albedo[0] * 0.55f + 0.40f;
		albedo[1] = albedo[1] * 0.55f + 0.35f;
		albedo[2] = albedo[2] * 0.55f + 0.30f;
	}
	emit = is_weapon ? 0.35f : 0.08f;
	if (ent->flags & RF_SHELL_RED) {
		albedo[0] = 1.0f; albedo[1] = 0.25f; albedo[2] = 0.25f; emit = 0.5f;
	} else if (ent->flags & RF_SHELL_GREEN) {
		albedo[0] = 0.25f; albedo[1] = 1.0f; albedo[2] = 0.25f; emit = 0.5f;
	} else if (ent->flags & RF_SHELL_BLUE) {
		albedo[0] = 0.25f; albedo[1] = 0.25f; albedo[2] = 1.0f; emit = 0.5f;
	}

	for (mesh = alias->meshes, lastMesh = mesh + alias->numMeshes; mesh != lastMesh; mesh++) {
		aliasVertex_t *v, *ov;
		int i, t;

		if (!mesh->numVerts || !mesh->numTris || !mesh->vertexes || !mesh->indices)
			continue;

		v = mesh->vertexes + newframeIdx * mesh->numVerts;
		ov = mesh->vertexes + oldframeIdx * mesh->numVerts;

		for (t = 0; t < mesh->numTris; t++) {
			float local[3][3], world[3][3], e1[3], e2[3], n[3], len;
			dlg_tri_t *tri;
			index_t i0, i1, i2;

			if (dlg_num_tris >= DLG_MAX_TRIS)
				return;
			if (dlg_frame_ent_tris >= DLG_MAX_ENT_TRIS)
				return;

			i0 = mesh->indices[t * 3 + 0];
			i1 = mesh->indices[t * 3 + 1];
			i2 = mesh->indices[t * 3 + 2];
			if (i0 >= (index_t)mesh->numVerts || i1 >= (index_t)mesh->numVerts || i2 >= (index_t)mesh->numVerts)
				continue;

			for (i = 0; i < 3; i++) {
				index_t idx = (i == 0) ? i0 : (i == 1) ? i1 : i2;
				aliasVertex_t *a = &v[idx];
				if (newframeIdx == oldframeIdx) {
					local[i][0] = move[0] + a->point[0] * newScale[0];
					local[i][1] = move[1] + a->point[1] * newScale[1];
					local[i][2] = move[2] + a->point[2] * newScale[2];
				} else {
					aliasVertex_t *b = &ov[idx];
					local[i][0] = move[0] + b->point[0] * oldScale[0] + a->point[0] * newScale[0];
					local[i][1] = move[1] + b->point[1] * oldScale[1] + a->point[1] * newScale[1];
					local[i][2] = move[2] + b->point[2] * oldScale[2] + a->point[2] * newScale[2];
				}
				DLG_LocalToWorld(ent->origin, tAxis, local[i], world[i]);
			}

			VectorSubtract(world[1], world[0], e1);
			VectorSubtract(world[2], world[0], e2);
			n[0] = e1[1] * e2[2] - e1[2] * e2[1];
			n[1] = e1[2] * e2[0] - e1[0] * e2[2];
			n[2] = e1[0] * e2[1] - e1[1] * e2[0];
			len = (float)sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]);
			if (len < 1e-6f)
				continue;
			n[0] /= len; n[1] /= len; n[2] /= len;

			tri = &dlg_tris[dlg_num_tris++];
			tri->v0[0] = world[0][0]; tri->v0[1] = world[0][1]; tri->v0[2] = world[0][2]; tri->v0[3] = 0;
			tri->v1[0] = world[1][0]; tri->v1[1] = world[1][1]; tri->v1[2] = world[1][2]; tri->v1[3] = 0;
			tri->v2[0] = world[2][0]; tri->v2[1] = world[2][1]; tri->v2[2] = world[2][2]; tri->v2[3] = 0;
			tri->n[0] = n[0]; tri->n[1] = n[1]; tri->n[2] = n[2]; tri->n[3] = 0;
			tri->albedo[0] = albedo[0]; tri->albedo[1] = albedo[1]; tri->albedo[2] = albedo[2];
			tri->albedo[3] = emit;
			dlg_frame_ent_tris++;
			added++;
		}
	}

	if (added > 0)
		dlg_frame_ents++;
}

static void DLG_AddFrameEntities(void)
{
	entity_t *ent, *lastE;

	dlg_frame_ents = 0;
	dlg_frame_ent_tris = 0;
	if (!r_newrefdef.num_entities || !r_newrefdef.entities)
		return;

	lastE = r_newrefdef.entities + r_newrefdef.num_entities;
	for (ent = r_newrefdef.entities; ent != lastE; ent++) {
		if (ent->flags & (RF_BEAM | RF_VIEWERMODEL))
			continue;
		/* Always keep the view weapon; skip only faint alpha FX. */
		if (!(ent->flags & RF_WEAPONMODEL)
			&& (ent->flags & RF_TRANSLUCENT) && !(ent->flags & RF_SHELL_MASK)
			&& ent->alpha < 0.85f)
			continue;
		DLG_AddAliasEntity(ent);
		if (dlg_frame_ent_tris >= DLG_MAX_ENT_TRIS || dlg_num_tris >= DLG_MAX_TRIS)
			break;
	}
}

static qboolean DLG_UploadAccel(void)
{
	dlg_triBuf = [dlg_device newBufferWithBytes:dlg_tris
										length:sizeof(dlg_tri_t) * (size_t)dlg_num_tris
									   options:MTLResourceStorageModeShared];
	dlg_nodeBuf = [dlg_device newBufferWithBytes:dlg_nodes
										 length:sizeof(dlg_node_t) * (size_t)dlg_num_nodes
										options:MTLResourceStorageModeShared];
	dlg_lightBuf = [dlg_device newBufferWithBytes:dlg_lights
										  length:sizeof(dlg_light_t) * (size_t)(dlg_num_lights > 0 ? dlg_num_lights : 1)
										 options:MTLResourceStorageModeShared];
	return (dlg_triBuf && dlg_nodeBuf && dlg_lightBuf) ? true : false;
}

static qboolean DLG_RebuildBVH(void)
{
	int i, *order;

	if (dlg_num_tris < 1)
		return false;

	order = (int *)malloc(sizeof(int) * (size_t)dlg_num_tris);
	if (!order)
		return false;
	for (i = 0; i < dlg_num_tris; i++)
		order[i] = i;

	dlg_num_nodes = 0;
	DLG_BuildNode(order, 0, dlg_num_tris);
	if (!DLG_CompactLeaves(order)) {
		free(order);
		return false;
	}
	free(order);
	return true;
}

/* World + animated alias entities for the current frame. */
static qboolean DLG_BuildFrameWithEntities(void)
{
	if (!dlg_world_tris || dlg_world_num_tris < 1)
		return false;
	if (!dlg_tris || !dlg_nodes)
		return false;

	dlg_num_tris = dlg_world_num_tris;
	memcpy(dlg_tris, dlg_world_tris, sizeof(dlg_tri_t) * (size_t)dlg_world_num_tris);

	DLG_AddFrameEntities();

	if (!DLG_RebuildBVH())
		return false;
	if (!DLG_UploadAccel())
		return false;
	dlg_bufs_world_only = false; /* includes alias entities */
	return true;
}

static qboolean DLG_BuildWorld(void)
{
	int i;

	if (!r_worldmodel)
		return false;

	if (!dlg_tris)
		dlg_tris = (dlg_tri_t *)malloc(sizeof(dlg_tri_t) * DLG_MAX_TRIS);
	if (!dlg_nodes)
		dlg_nodes = (dlg_node_t *)malloc(sizeof(dlg_node_t) * DLG_MAX_NODES);
	if (!dlg_tris || !dlg_nodes)
		return false;

	dlg_num_tris = 0;
	dlg_num_nodes = 0;
	for (i = 0; i < r_worldmodel->numsurfaces; i++)
		DLG_AddSurfaceTris(r_worldmodel->surfaces + i);

	if (dlg_num_tris < 1)
		return false;

	if (!DLG_RebuildBVH())
		return false;

	/* Cache compacted world tris for per-frame entity merges. */
	free(dlg_world_tris);
	dlg_world_num_tris = dlg_num_tris;
	dlg_world_tris = (dlg_tri_t *)malloc(sizeof(dlg_tri_t) * (size_t)dlg_world_num_tris);
	if (!dlg_world_tris)
		return false;
	memcpy(dlg_world_tris, dlg_tris, sizeof(dlg_tri_t) * (size_t)dlg_world_num_tris);

	DLG_CollectLights();

	if (!DLG_UploadAccel())
		return false;

	dlg_bufs_world_only = true;
	dlg_world_key = r_worldmodel;
	Com_Printf("dynlight: GPU BVH %i tris, %i nodes, %i lights\n",
		dlg_num_tris, dlg_num_nodes, dlg_num_lights);
	return true;
}

static void DLG_FillSkyUniforms(dlg_uniforms_t *u)
{
	vec3_t up = {0, 0, 1}, sun = {0.52f, 0.28f, 0.81f}, sky;
	float len;

	len = (float)sqrt(sun[0]*sun[0]+sun[1]*sun[1]+sun[2]*sun[2]);
	if (len > 1e-4f) { sun[0]/=len; sun[1]/=len; sun[2]/=len; }
	R_SampleSkyColor(up, sky);
	u->skyTint[0] = sky[0] * 1.35f + 0.08f;
	u->skyTint[1] = sky[1] * 1.25f + 0.06f;
	u->skyTint[2] = sky[2] * 1.15f + 0.05f;
	u->skyTint[3] = 0;
	u->sunDir[0] = sun[0];
	u->sunDir[1] = sun[1];
	u->sunDir[2] = sun[2];
	u->sunDir[3] = 0;
}

/* ---- public API ------------------------------------------------------- */

extern "C" qboolean DL_GPU_Init(void)
{
	NSError *err = nil;
	id<MTLFunction> fPath, fLuxel;

	dlg_ready = false;
	dlg_device = MTLCreateSystemDefaultDevice();
	if (!dlg_device) {
		Com_Printf("dynlight: no Metal device\n");
		return false;
	}
	dlg_queue = [dlg_device newCommandQueue];
	if (!dlg_queue)
		return false;

	dlg_lib = [dlg_device newLibraryWithSource:DLG_ShaderSource() options:nil error:&err];
	if (!dlg_lib) {
		Com_Printf("dynlight: Metal library failed: %s\n",
			err ? [[err localizedDescription] UTF8String] : "?");
		return false;
	}
	fPath = [dlg_lib newFunctionWithName:@"path_trace"];
	fLuxel = [dlg_lib newFunctionWithName:@"bake_luxels"];
	if (!fPath || !fLuxel)
		return false;
	dlg_pipe_path = [dlg_device newComputePipelineStateWithFunction:fPath error:&err];
	dlg_pipe_luxel = [dlg_device newComputePipelineStateWithFunction:fLuxel error:&err];
	if (!dlg_pipe_path || !dlg_pipe_luxel) {
		Com_Printf("dynlight: Metal PSO failed: %s\n",
			err ? [[err localizedDescription] UTF8String] : "?");
		return false;
	}
	dlg_uniformBuf = [dlg_device newBufferWithLength:sizeof(dlg_uniforms_t)
											 options:MTLResourceStorageModeShared];
	if (!dlg_uniformBuf)
		return false;

	dlg_ready = true;
	Com_Printf("dynlight: Metal luxel baker ready (%s)\n",
		[[dlg_device name] UTF8String]);
	return true;
}

extern "C" void DL_GPU_Shutdown(void)
{
	dlg_triBuf = nil;
	dlg_nodeBuf = nil;
	dlg_lightBuf = nil;
	dlg_outBuf = nil;
	dlg_zBuf = nil;
	dlg_uniformBuf = nil;
	dlg_luxelInBuf = nil;
	dlg_luxelOutBuf = nil;
	dlg_pipe_path = nil;
	dlg_pipe_luxel = nil;
	dlg_lib = nil;
	dlg_queue = nil;
	dlg_device = nil;
	free(dlg_tris); dlg_tris = NULL;
	free(dlg_nodes); dlg_nodes = NULL;
	free(dlg_world_tris); dlg_world_tris = NULL;
	dlg_num_tris = dlg_num_nodes = 0;
	dlg_world_num_tris = 0;
	dlg_bufs_world_only = false;
	dlg_world_key = NULL;
	dlg_ready = false;
	dlg_out_cap = dlg_luxel_cap = 0;
}

extern "C" qboolean DL_GPU_Active(void)
{
	return dlg_ready;
}

extern "C" void DL_GPU_GetFrameEntStats(int *outEnts, int *outTris)
{
	if (outEnts)
		*outEnts = dlg_frame_ents;
	if (outTris)
		*outTris = dlg_frame_ent_tris;
}

extern "C" void DL_GPU_InvalidateWorld(void)
{
	dlg_world_key = NULL;
	dlg_triBuf = nil;
	dlg_nodeBuf = nil;
	dlg_lightBuf = nil;
	dlg_num_tris = 0;
	dlg_num_nodes = 0;
	free(dlg_world_tris); dlg_world_tris = NULL;
	dlg_world_num_tris = 0;
	dlg_bufs_world_only = false;
}

extern "C" qboolean DL_GPU_EnsureWorld(void)
{
	if (!dlg_ready)
		return false;
	if (dlg_world_key == r_worldmodel && dlg_world_tris && dlg_world_num_tris > 0)
		return true;
	return DLG_BuildWorld();
}

static qboolean DLG_RestoreWorldBVH(void);

extern "C" qboolean DL_GPU_PathTrace(int w, int h, float tanx, float tany,
	const float origin[3], const float forward[3], const float left[3], const float up[3],
	float skylight, float lightscale, int bounces, int spp, unsigned seed,
	float *outRGB, float *outZ, qboolean with_entities)
{
	dlg_uniforms_t *u;
	id<MTLCommandBuffer> cmd;
	id<MTLComputeCommandEncoder> enc;
	MTLSize grid, tg;
	size_t need;
	NSUInteger tgSize;

	if (!dlg_ready || !outRGB || w < 1 || h < 1)
		return false;
	if (!DL_GPU_EnsureWorld())
		return false;
	/* Fullscreen path merges weapon/monsters/items. Hybrid spot lights
	 * only need the cached world BVH — rebuilding it every frame is the hitch. */
	if (with_entities) {
		if (!DLG_BuildFrameWithEntities())
			return false;
	} else if (!DLG_RestoreWorldBVH()) {
		return false;
	}

	need = (size_t)w * (size_t)h * 3 * sizeof(float);
	if (!dlg_outBuf || dlg_out_cap < need) {
		dlg_outBuf = [dlg_device newBufferWithLength:need options:MTLResourceStorageModeShared];
		dlg_zBuf = [dlg_device newBufferWithLength:(size_t)w * h * sizeof(float)
										   options:MTLResourceStorageModeShared];
		dlg_out_cap = need;
		if (!dlg_outBuf || !dlg_zBuf)
			return false;
	}

	if (spp < 1) spp = 1;
	if (spp > 16) spp = 16;

	u = (dlg_uniforms_t *)[dlg_uniformBuf contents];
	memset(u, 0, sizeof(*u));
	u->origin[0] = origin[0]; u->origin[1] = origin[1]; u->origin[2] = origin[2];
	u->forward[0] = forward[0]; u->forward[1] = forward[1]; u->forward[2] = forward[2];
	u->left[0] = left[0]; u->left[1] = left[1]; u->left[2] = left[2];
	u->up[0] = up[0]; u->up[1] = up[1]; u->up[2] = up[2];
	u->tanx = tanx; u->tany = tany;
	u->skylight = skylight; u->lightscale = lightscale;
	u->width = w; u->height = h;
	u->bounces = bounces > 0 ? 1 : 0;
	u->numLights = dlg_num_lights;
	u->seed = seed;
	u->numNodes = dlg_num_nodes;
	u->numTris = dlg_num_tris;
	u->modulate = 1.0f;
	u->spp = spp;
	DLG_FillSkyUniforms(u);

	cmd = [dlg_queue commandBuffer];
	enc = [cmd computeCommandEncoder];
	[enc setComputePipelineState:dlg_pipe_path];
	[enc setBuffer:dlg_triBuf offset:0 atIndex:0];
	[enc setBuffer:dlg_nodeBuf offset:0 atIndex:1];
	[enc setBuffer:dlg_lightBuf offset:0 atIndex:2];
	[enc setBuffer:dlg_outBuf offset:0 atIndex:3];
	[enc setBuffer:dlg_zBuf offset:0 atIndex:4];
	[enc setBuffer:dlg_uniformBuf offset:0 atIndex:5];

	tgSize = dlg_pipe_path.maxTotalThreadsPerThreadgroup;
	if (tgSize > 256) tgSize = 256;
	tg = MTLSizeMake(16, tgSize / 16, 1);
	if (tg.height < 1) tg.height = 1;
	grid = MTLSizeMake((NSUInteger)w, (NSUInteger)h, 1);
	[enc dispatchThreads:grid threadsPerThreadgroup:tg];
	[enc endEncoding];
	[cmd commit];
	[cmd waitUntilCompleted];

	memcpy(outRGB, [dlg_outBuf contents], need);
	if (outZ)
		memcpy(outZ, [dlg_zBuf contents], (size_t)w * h * sizeof(float));
	return true;
}

/* Re-upload world-only BVH (path mode may have merged entities into GPU buffers). */
static qboolean DLG_RestoreWorldBVH(void)
{
	if (!dlg_world_tris || dlg_world_num_tris < 1 || !dlg_tris || !dlg_nodes)
		return false;
	if (dlg_bufs_world_only && dlg_triBuf && dlg_nodeBuf)
		return true;
	dlg_num_tris = dlg_world_num_tris;
	memcpy(dlg_tris, dlg_world_tris, sizeof(dlg_tri_t) * (size_t)dlg_world_num_tris);
	if (!DLG_RebuildBVH())
		return false;
	if (!DLG_UploadAccel())
		return false;
	dlg_bufs_world_only = true;
	return true;
}

extern "C" qboolean DL_GPU_BakeLuxels(int count, const float *posNormal,
	float skylight, float lightscale, float modulate, int spp, unsigned seed,
	float *outRGB)
{
	dlg_uniforms_t *u;
	id<MTLCommandBuffer> cmd;
	id<MTLComputeCommandEncoder> enc;
	MTLSize grid, tg;
	size_t inBytes, outBytes;
	NSUInteger tgSize;

	if (!dlg_ready || count < 1 || !posNormal || !outRGB)
		return false;
	if (!DL_GPU_EnsureWorld())
		return false;
	if (!DLG_RestoreWorldBVH())
		return false;

	inBytes = (size_t)count * 6 * sizeof(float);
	outBytes = (size_t)count * 3 * sizeof(float);
	if (!dlg_luxelInBuf || dlg_luxel_cap < inBytes) {
		dlg_luxelInBuf = [dlg_device newBufferWithLength:inBytes options:MTLResourceStorageModeShared];
		dlg_luxelOutBuf = [dlg_device newBufferWithLength:outBytes options:MTLResourceStorageModeShared];
		dlg_luxel_cap = inBytes;
		if (!dlg_luxelInBuf || !dlg_luxelOutBuf)
			return false;
	}

	memcpy([dlg_luxelInBuf contents], posNormal, inBytes);

	if (spp < 2) spp = 2;
	if (spp > 16) spp = 16;

	u = (dlg_uniforms_t *)[dlg_uniformBuf contents];
	memset(u, 0, sizeof(*u));
	u->skylight = skylight;
	u->lightscale = lightscale;
	u->modulate = modulate;
	u->width = count; /* luxel count */
	u->height = 1;
	u->bounces = 0;
	u->numLights = dlg_num_lights;
	u->seed = seed;
	u->numNodes = dlg_num_nodes;
	u->numTris = dlg_num_tris;
	u->spp = spp;
	DLG_FillSkyUniforms(u);
	u->sunDir[0] = 0.52f; u->sunDir[1] = 0.28f; u->sunDir[2] = 0.81f;

	cmd = [dlg_queue commandBuffer];
	enc = [cmd computeCommandEncoder];
	[enc setComputePipelineState:dlg_pipe_luxel];
	[enc setBuffer:dlg_triBuf offset:0 atIndex:0];
	[enc setBuffer:dlg_nodeBuf offset:0 atIndex:1];
	[enc setBuffer:dlg_lightBuf offset:0 atIndex:2];
	[enc setBuffer:dlg_luxelInBuf offset:0 atIndex:3];
	[enc setBuffer:dlg_luxelOutBuf offset:0 atIndex:4];
	[enc setBuffer:dlg_uniformBuf offset:0 atIndex:5];

	tgSize = dlg_pipe_luxel.maxTotalThreadsPerThreadgroup;
	if (tgSize > 256) tgSize = 256;
	tg = MTLSizeMake(tgSize, 1, 1);
	grid = MTLSizeMake((NSUInteger)count, 1, 1);
	[enc dispatchThreads:grid threadsPerThreadgroup:tg];
	[enc endEncoding];
	[cmd commit];
	[cmd waitUntilCompleted];

	memcpy(outRGB, [dlg_luxelOutBuf contents], outBytes);
	return true;
}
