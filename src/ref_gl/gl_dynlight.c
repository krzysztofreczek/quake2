/*
 * Dynamic lightmap baker for Quake II (OpenGL).
 *
 * Progressive sky-visibility luxel bake into the stock lightmap atlas,
 * optional baked reflection layer, entity/weapon lighting, and entity
 * wall shadows. No fullscreen path tracer.
 *
 * Console (archive):
 *   dl_enable 1
 *   dl_gpu 1           Metal luxel bake (macOS)
 *   dl_scale 2         bake budget quality
 *   dl_skylight 2.4
 *   dl_reflect 0.25    0 disables reflections
 *   dl_entity_light 1
 *   dl_weapon_light 1
 *   dl_entity_shadows 1
 *   dl_threads 0       0 = auto
 */
#include "gl_local.h"

#include <pthread.h>
#include <stdarg.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#ifdef __APPLE__
#include "gl_dynlight_gpu.h"
#endif

#define DL_MAX_DIST		16384.0f
#define DL_EPS			0.125f
#define DL_MAX_LIGHTS	384
#define DL_MAX_THREADS	16
#define DL_STACK		72
#define DL_MAX_ENTS		128
#define DL_LM_BUDGET_BASE	256

typedef struct dl_ent_s {
	vec3_t		origin;
	vec3_t		axis[3];
	vec3_t		mins;
	vec3_t		maxs;
	vec3_t		albedo;
	float		radius;		/* approx half-extent for shadow caster filter */
	qboolean	valid;
} dl_ent_t;

typedef struct {
	qboolean	hit;
	qboolean	sky;
	qboolean	is_entity;
	float		t;
	vec3_t		pos;
	vec3_t		normal;
	msurface_t	*surf;
	const dl_ent_t	*ent;
} dl_hit_t;

typedef struct {
	vec3_t		origin;
	vec3_t		dir;
} dl_ray_t;

typedef struct {
	msurface_t	*surf;
	vec3_t		center;
	vec3_t		emit;
	float		area;
	float		weight;
} dl_light_t;

typedef struct {
	int			y0, y1;
	unsigned	seed;
	int			mode;		/* 0 = full primary, 1 = reflection only */
} dl_job_t;

static cvar_t	*dl_enable;
static cvar_t	*dl_scale;
static cvar_t	*dl_mode;
static cvar_t	*dl_bounces;
static cvar_t	*dl_accum;
static cvar_t	*dl_exposure;
static cvar_t	*dl_lightscale;
static cvar_t	*dl_skylight;
static cvar_t	*dl_reflect;
static cvar_t	*dl_threads;
static cvar_t	*dl_weapon_light;
static cvar_t	*dl_entity_light;
static cvar_t	*dl_entity_shadows;
static cvar_t	*dl_dump;
static cvar_t	*dl_gpu;
static cvar_t	*dl_spp;
static cvar_t	*dl_log;
static cvar_t	*dl_focus;	/* >0: only bake surfaces within this radius of view */
static cvar_t	*dl_debug;	/* 0 off, 1=sunvis, 2=skyvis, 3=local-emit falsecolor */
static FILE		*dl_runlog;
static int		dl_runlog_frame;

static byte		*dl_pixels;
static float	*dl_frame_buf;
static float	*dl_accum_buf;
static float	*dl_zeye;
static int		dl_buf_w, dl_buf_h, dl_buf_size;

extern float	skybox_farz;
static GLuint	dl_texnum;
static qboolean	dl_tex_ready;
static GLuint	dl_refl_texnum;
static qboolean	dl_refl_tex_ready;
static byte		*dl_refl_pixels;

static dl_light_t	dl_lights[DL_MAX_LIGHTS];
static int			dl_num_lights;
static float		dl_light_sum;
static dl_light_t	dl_skylights[DL_MAX_LIGHTS];
static int			dl_num_skylights;
static const bspModel_t	*dl_light_world;

static dl_ent_t		dl_ents[DL_MAX_ENTS];
static int			dl_num_ents;
static int			dl_lm_cursor;
static int			dl_lm_surf_cursor;
static int			dl_lm_algo;
static int			dl_lm_fullpass_done;	/* 0 until every bakeable luxel surface is done once */

static vec3_t	dl_prev_org;
static vec3_t	dl_prev_fwd;
static int		dl_first_frame = 1;

static float	dl_tanx, dl_tany;
static int		dl_w, dl_h;
static unsigned	dl_frame_seed;
static int		dl_stat_hit, dl_stat_sky, dl_stat_miss;
static int		dl_stat_sun_rays, dl_stat_sun_hit, dl_stat_sun_esc;
static int		dl_stat_luxels, dl_stat_luxel_sun;

static void DL_RunLog(const char *fmt, ...)
{
	va_list argptr;
	char msg[1024];
	time_t now;
	struct tm *tm;

	if (!dl_log || !dl_log->integer)
		return;

	va_start(argptr, fmt);
	vsnprintf(msg, sizeof(msg), fmt, argptr);
	va_end(argptr);

	Com_Printf("%s", msg);

	if (!dl_runlog) {
		/* Project-local run log so the agent can track sessions */
		dl_runlog = fopen("/Users/h8/_dev/quake2/logs/dl-latest.log", "a");
		if (dl_runlog) {
			time(&now);
			tm = localtime(&now);
			fprintf(dl_runlog, "\n======== DL session %04d-%02d-%02d %02d:%02d:%02d ========\n",
				tm ? tm->tm_year + 1900 : 0,
				tm ? tm->tm_mon + 1 : 0,
				tm ? tm->tm_mday : 0,
				tm ? tm->tm_hour : 0,
				tm ? tm->tm_min : 0,
				tm ? tm->tm_sec : 0);
			fflush(dl_runlog);
		}
	}
	if (dl_runlog) {
		fputs(msg, dl_runlog);
		fflush(dl_runlog);
	}
}

static unsigned DL_Rand(unsigned *s)
{
	unsigned x = *s;
	x ^= x << 13;
	x ^= x >> 17;
	x ^= x << 5;
	*s = x ? x : 0xA341316Cu;
	return x;
}

static float DL_Frand(unsigned *s)
{
	return (DL_Rand(s) & 0xFFFFFF) * (1.0f / 16777216.0f);
}

static void DL_SunDir(vec3_t dir)
{
	/*
	 * Bright morning sun from the west / spawn-left.
	 * base1 SP start angle 135 → forward (-X,+Y); left ≈ west/southwest.
	 * Elevation high enough to enter roof shafts, still low for long shadows.
	 */
	dir[0] = -0.55f;
	dir[1] = -0.45f;
	dir[2] = 0.70f;
	VectorNormalize(dir);
}

static void DL_SkyColor(const vec3_t dir, vec3_t out)
{
	float sun, blend;
	vec3_t sunDir, tex, morning;

	/*
	 * Force cold morning into the bake. Stock skybox reads evening/red and
	 * was pulling the whole scene warm even when shade contrast was right.
	 */
	R_SampleSkyColor(dir, tex);
	morning[0] = 0.55f;
	morning[1] = 0.78f;
	morning[2] = 1.15f;
	blend = 0.82f;
	out[0] = tex[0] * (1.0f - blend) + morning[0] * blend;
	out[1] = tex[1] * (1.0f - blend) + morning[1] * blend;
	out[2] = tex[2] * (1.0f - blend) + morning[2] * blend;
	out[0] = out[0] * 0.88f + 0.06f;
	out[1] = out[1] * 1.05f + 0.08f;
	out[2] = out[2] * 1.22f + 0.10f;

	DL_SunDir(sunDir);
	sun = DotProduct(dir, sunDir);
	if (sun > 0.0f) {
		sun = sun * sun;
		sun = sun * sun;
		/* Cool bright disk */
		out[0] += sun * 2.8f;
		out[1] += sun * 4.2f;
		out[2] += sun * 5.6f;
	}
}

static qboolean DL_RayAABB(const vec3_t o, const vec3_t d, float tmin, float tmax, const float *mins, const float *maxs)
{
	int i;

	for (i = 0; i < 3; i++) {
		if (d[i] > -1e-8f && d[i] < 1e-8f) {
			if (o[i] < mins[i] || o[i] > maxs[i])
				return false;
		} else {
			float inv = 1.0f / d[i];
			float t0 = (mins[i] - o[i]) * inv;
			float t1 = (maxs[i] - o[i]) * inv;
			if (t0 > t1) {
				float tmp = t0;
				t0 = t1;
				t1 = tmp;
			}
			if (t0 > tmin) tmin = t0;
			if (t1 < tmax) tmax = t1;
			if (tmax < tmin)
				return false;
		}
	}
	return true;
}

static qboolean DL_PointInPoly(const msurface_t *surf, const vec3_t p)
{
	const glpoly_t *poly;
	const float *verts, *a, *b, *c;
	vec3_t ab, bc, ca, ap, bp, cp, n, cr;
	int i, nv;
	float area2, tola, u, v, w;

	poly = surf->polys;
	if (!poly || poly->numverts < 3)
		return false;

	verts = &poly->verts[0][0];
	nv = poly->numverts;
	a = verts;
	for (i = 1; i < nv - 1; i++) {
		b = verts + i * VERTEXSIZE;
		c = verts + (i + 1) * VERTEXSIZE;
		VectorSubtract(b, a, ab);
		VectorSubtract(c, a, ca);
		CrossProduct(ab, ca, n);
		area2 = DotProduct(n, n);
		if (area2 < 1.0f)
			continue;
		tola = area2 * 0.05f;
		VectorSubtract(c, b, bc);
		VectorSubtract(a, c, ca);
		VectorSubtract(p, a, ap);
		VectorSubtract(p, b, bp);
		VectorSubtract(p, c, cp);
		CrossProduct(ab, ap, cr);
		u = DotProduct(cr, n);
		CrossProduct(bc, bp, cr);
		v = DotProduct(cr, n);
		CrossProduct(ca, cp, cr);
		w = DotProduct(cr, n);
		if ((u >= -tola && v >= -tola && w >= -tola) ||
			(u <= tola && v <= tola && w <= tola))
			return true;
	}
	return false;
}

static void DL_SurfNormal(const msurface_t *surf, vec3_t n)
{
	if (!surf || !surf->plane) {
		VectorSet(n, 0.0f, 0.0f, 1.0f);
		return;
	}
	VectorCopy(surf->plane->normal, n);
	if (surf->flags & SURF_PLANEBACK)
		VectorNegate(n, n);
}

static qboolean DL_IntersectSurf(const msurface_t *surf, const vec3_t o, const vec3_t d, float tmin, float tmax, float *t_out, vec3_t pos, vec3_t n)
{
	float dist, denom, t;
	vec3_t p;

	if (!surf || !surf->plane)
		return false;
	/*
	 * Skip NODRAW and translucent faces (window glass / grates). Treating
	 * TRANS as opaque blocked morning sun through grated openings → F2
	 * sunvis went black and hard sun pools never formed.
	 */
	if (!surf->texinfo || (surf->texinfo->flags & (SURF_NODRAW | SURF_TRANS33 | SURF_TRANS66)))
		return false;
	if (!surf->polys)
		return false;

	DL_SurfNormal(surf, n);
	denom = DotProduct(d, n);
	if (denom > -1e-5f)
		return false;

	if (surf->flags & SURF_PLANEBACK)
		dist = DotProduct(o, n) + surf->plane->dist;
	else
		dist = DotProduct(o, n) - surf->plane->dist;
	t = -dist / denom;
	if (t < tmin || t > tmax)
		return false;

	VectorMA(o, t, d, p);
	if (!DL_PointInPoly(surf, p))
		return false;

	*t_out = t;
	VectorCopy(p, pos);
	return true;
}

static void DL_TestLeaf(const mleaf_t *leaf, const vec3_t o, const vec3_t d, float tmin, float tmax, dl_hit_t *hit)
{
	msurface_t **mark;
	int c;
	float t;
	vec3_t pos, n;

	mark = leaf->firstmarksurface;
	c = leaf->nummarksurfaces;
	while (c-- > 0) {
		msurface_t *surf = *mark++;
		if (DL_IntersectSurf(surf, o, d, tmin, hit->hit ? hit->t : tmax, &t, pos, n)) {
			hit->hit = true;
			hit->t = t;
			hit->surf = surf;
			VectorCopy(pos, hit->pos);
			VectorCopy(n, hit->normal);
			hit->sky = (surf->texinfo->flags & SURF_SKY) ? true : false;
			tmax = t;
		}
	}
}

static void DL_Traverse(const mnode_t *node, const vec3_t o, const vec3_t d, float tmin, float tmax, dl_hit_t *hit)
{
	const mnode_t *stack[DL_STACK];
	int sp = 0;

	(void)tmin;
	stack[sp++] = node;

	while (sp > 0) {
		const mnode_t *n;
		const cplane_t *plane;
		float dist, denom;
		int near_child, i;
		msurface_t *surf;
		float t, nearest;
		vec3_t pos, nm;

		n = stack[--sp];
		nearest = hit->hit ? hit->t : tmax;
		if (!DL_RayAABB(o, d, 0.0f, nearest, n->minmaxs, n->minmaxs + 3))
			continue;

		if (n->contents != CONTENTS_NODE) {
			if (n->contents != CONTENTS_SOLID)
				DL_TestLeaf((const mleaf_t *)n, o, d, 0.0f, nearest, hit);
			continue;
		}

		surf = r_worldmodel->surfaces + n->firstsurface;
		for (i = 0; i < n->numsurfaces; i++, surf++) {
			if (DL_IntersectSurf(surf, o, d, 0.0f, nearest, &t, pos, nm)) {
				hit->hit = true;
				hit->t = t;
				hit->surf = surf;
				VectorCopy(pos, hit->pos);
				VectorCopy(nm, hit->normal);
				hit->sky = (surf->texinfo && (surf->texinfo->flags & SURF_SKY)) ? true : false;
				nearest = t;
			}
		}

		plane = n->plane;
		if (plane->type < 3) {
			dist = o[plane->type] - plane->dist;
			denom = d[plane->type];
		} else {
			dist = DotProduct(o, plane->normal) - plane->dist;
			denom = DotProduct(d, plane->normal);
		}
		near_child = (dist >= 0.0f) ? 0 : 1;
		(void)denom;

		if (sp < DL_STACK - 1) {
			stack[sp++] = n->children[near_child ^ 1];
			stack[sp++] = n->children[near_child];
		}
	}
}

static qboolean DL_RayOrientedAABB(const vec3_t o, const vec3_t d, float tmin, float tmax,
	const dl_ent_t *e, float *t_out, vec3_t pos, vec3_t n)
{
	vec3_t localO, localD, hitLocal, absD;
	float t0 = tmin, t1 = tmax;
	int i, axis = -1;

	for (i = 0; i < 3; i++) {
		localO[i] = (o[0] - e->origin[0]) * e->axis[i][0]
			+ (o[1] - e->origin[1]) * e->axis[i][1]
			+ (o[2] - e->origin[2]) * e->axis[i][2];
		localD[i] = d[0] * e->axis[i][0] + d[1] * e->axis[i][1] + d[2] * e->axis[i][2];
		absD[i] = fabsf(localD[i]);
	}

	for (i = 0; i < 3; i++) {
		if (absD[i] < 1e-8f) {
			if (localO[i] < e->mins[i] || localO[i] > e->maxs[i])
				return false;
		} else {
			float inv = 1.0f / localD[i];
			float nearT = (e->mins[i] - localO[i]) * inv;
			float farT = (e->maxs[i] - localO[i]) * inv;
			int hitAxis = i;
			if (nearT > farT) {
				float tmp = nearT;
				nearT = farT;
				farT = tmp;
			}
			if (nearT > t0) {
				t0 = nearT;
				axis = hitAxis;
			}
			if (farT < t1)
				t1 = farT;
			if (t0 > t1)
				return false;
		}
	}

	if (t0 < tmin || t0 > tmax)
		return false;

	VectorMA(o, t0, d, pos);
	for (i = 0; i < 3; i++)
		hitLocal[i] = localO[i] + localD[i] * t0;

	VectorClear(n);
	if (axis < 0) {
		float best = -1.0f;
		for (i = 0; i < 3; i++) {
			float a = fabsf(hitLocal[i] - e->mins[i]);
			float b = fabsf(hitLocal[i] - e->maxs[i]);
			if (a < b && (best < 0.0f || a < best)) {
				best = a;
				axis = i;
			} else if (best < 0.0f || b < best) {
				best = b;
				axis = i;
			}
		}
	}
	if (axis < 0)
		axis = 2;
	{
		float sign = (hitLocal[axis] > 0.5f * (e->mins[axis] + e->maxs[axis])) ? 1.0f : -1.0f;
		n[0] = e->axis[axis][0] * sign;
		n[1] = e->axis[axis][1] * sign;
		n[2] = e->axis[axis][2] * sign;
	}
	*t_out = t0;
	return true;
}

static void DL_TraceEntities(const vec3_t o, const vec3_t d, float tmin, float tmax, dl_hit_t *hit)
{
	int i;

	for (i = 0; i < dl_num_ents; i++) {
		const dl_ent_t *e = &dl_ents[i];
		float t;
		vec3_t pos, n;

		if (!e->valid)
			continue;
		if (!DL_RayOrientedAABB(o, d, tmin, hit->hit ? hit->t : tmax, e, &t, pos, n))
			continue;
		hit->hit = true;
		hit->sky = false;
		hit->is_entity = true;
		hit->t = t;
		VectorCopy(pos, hit->pos);
		VectorCopy(n, hit->normal);
		hit->surf = NULL;
		hit->ent = e;
	}
}

static qboolean DL_Trace(const vec3_t o, const vec3_t d, float tmin, float tmax, dl_hit_t *hit)
{
	memset(hit, 0, sizeof(*hit));
	hit->t = tmax;
	if (r_worldmodel)
		DL_Traverse(r_worldmodel->nodes, o, d, tmin, tmax, hit);
	DL_TraceEntities(o, d, tmin, tmax, hit);
	return hit->hit;
}

static qboolean DL_Occluded(const vec3_t o, const vec3_t d, float tmax)
{
	dl_hit_t hit;
	return DL_Trace(o, d, DL_EPS, tmax - DL_EPS * 2.0f, &hit) && !hit.sky;
}

static void DL_AvgSkinAlbedo(image_t *image, vec3_t out)
{
	int i, n;
	double r = 0, g = 0, b = 0;
	const byte *p;

	VectorSet(out, 0.55f, 0.45f, 0.35f);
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

static void DL_CollectEntities(void)
{
	entity_t *ent, *lastE;

	dl_num_ents = 0;
	if (!r_newrefdef.num_entities)
		return;

	lastE = r_newrefdef.entities + r_newrefdef.num_entities;
	for (ent = r_newrefdef.entities; ent != lastE && dl_num_ents < DL_MAX_ENTS; ent++) {
		model_t *model;
		aliasModel_t *alias;
		aliasFrame_t *frame;
		dl_ent_t *e;
		image_t *skin;
		int f;

		if (ent->flags & (RF_BEAM | RF_VIEWERMODEL | RF_WEAPONMODEL | RF_TRANSLUCENT))
			continue;
		model = ent->model;
		if (!model || model->type != mod_alias || !model->aliasModel)
			continue;
		alias = model->aliasModel;
		if (!alias->numFrames || !alias->frames)
			continue;

		f = ent->frame % alias->numFrames;
		if (f < 0)
			f = 0;
		frame = &alias->frames[f];

		e = &dl_ents[dl_num_ents];
		memset(e, 0, sizeof(*e));
		VectorCopy(ent->origin, e->origin);
		VectorCopy(ent->axis[0], e->axis[0]);
		VectorCopy(ent->axis[1], e->axis[1]);
		VectorCopy(ent->axis[2], e->axis[2]);
		VectorCopy(frame->mins, e->mins);
		VectorCopy(frame->maxs, e->maxs);
		e->mins[0] -= 1.0f; e->mins[1] -= 1.0f; e->mins[2] -= 1.0f;
		e->maxs[0] += 1.0f; e->maxs[1] += 1.0f; e->maxs[2] += 1.0f;
		{
			vec3_t ext;
			VectorSubtract(e->maxs, e->mins, ext);
			/* Half-diagonal; skip tiny bobbing pickups as shadow casters. */
			e->radius = 0.5f * VectorLength(ext);
		}
		if (e->radius < 18.0f)
			continue;

		skin = ent->skin;
		if (!skin && alias->numMeshes && alias->meshes[0].numSkins)
			skin = alias->meshes[0].skins[0].image;
		DL_AvgSkinAlbedo(skin, e->albedo);
		if (ent->flags & RF_SHELL_RED) {
			e->albedo[0] = 1.0f; e->albedo[1] = 0.2f; e->albedo[2] = 0.2f;
		} else if (ent->flags & RF_SHELL_GREEN) {
			e->albedo[0] = 0.2f; e->albedo[1] = 1.0f; e->albedo[2] = 0.2f;
		} else if (ent->flags & RF_SHELL_BLUE) {
			e->albedo[0] = 0.2f; e->albedo[1] = 0.2f; e->albedo[2] = 1.0f;
		}
		e->valid = true;
		dl_num_ents++;
	}
}

static void DL_SampleTexture(const msurface_t *surf, const vec3_t p, vec3_t albedo)
{
	mtexinfo_t *tex;
	image_t *image;
	float s, t;
	int x, y, w, h;
	const byte *pix;

	VectorSet(albedo, 0.65f, 0.65f, 0.65f);
	tex = surf->texinfo;
	if (!tex)
		return;

	image = tex->image;
	if (tex->next && tex->numframes > 1) {
		int c = ((int)(r_newrefdef.time * 2.0f)) % tex->numframes;
		mtexinfo_t *step = tex;
		while (c-- > 0 && step->next)
			step = step->next;
		image = step->image;
	}
	if (!image || !image->pixels || image->width < 1 || image->height < 1)
		return;

	s = DotProduct(p, tex->vecs[0]) + tex->vecs[0][3];
	t = DotProduct(p, tex->vecs[1]) + tex->vecs[1][3];
	if (tex->flags & SURF_FLOWING)
		s -= r_newrefdef.time * 40.0f;

	w = image->width;
	h = image->height;
	x = (int)floorf(s) % w;
	y = (int)floorf(t) % h;
	if (x < 0) x += w;
	if (y < 0) y += h;

	pix = image->pixels + (y * w + x) * 3;
	albedo[0] = pix[0] * ONEDIV255;
	albedo[1] = pix[1] * ONEDIV255;
	albedo[2] = pix[2] * ONEDIV255;
}

static void DL_SampleLightmap(const msurface_t *surf, const vec3_t p, vec3_t lm)
{
	mtexinfo_t *tex;
	float s, t, ls, lt, fracs, fract;
	int smax, tmax, x0, y0, x1, y1, maps, idx00, idx10, idx01, idx11;
	byte *base;

	VectorSet(lm, 0.22f, 0.22f, 0.24f);
	if (!surf->samples || !surf->texinfo)
		return;
	if (surf->texinfo->flags & (SURF_SKY | SURF_WARP | SURF_TRANS33 | SURF_TRANS66))
		return;

	tex = surf->texinfo;
	s = DotProduct(p, tex->vecs[0]) + tex->vecs[0][3] - surf->texturemins[0];
	t = DotProduct(p, tex->vecs[1]) + tex->vecs[1][3] - surf->texturemins[1];
	smax = (surf->extents[0] >> 4) + 1;
	tmax = (surf->extents[1] >> 4) + 1;
	if (smax < 1 || tmax < 1)
		return;

	ls = s * (1.0f / 16.0f);
	lt = t * (1.0f / 16.0f);
	x0 = (int)floorf(ls);
	y0 = (int)floorf(lt);
	fracs = ls - x0;
	fract = lt - y0;
	if (x0 < 0) { x0 = 0; fracs = 0; }
	if (y0 < 0) { y0 = 0; fract = 0; }
	if (x0 >= smax) { x0 = smax - 1; fracs = 0; }
	if (y0 >= tmax) { y0 = tmax - 1; fract = 0; }
	x1 = x0 + 1; if (x1 >= smax) x1 = smax - 1;
	y1 = y0 + 1; if (y1 >= tmax) y1 = tmax - 1;

	VectorClear(lm);
	base = surf->samples;
	for (maps = 0; maps < MAXLIGHTMAPS && surf->styles[maps] != 255; maps++) {
		float sr = r_newrefdef.lightstyles[surf->styles[maps]].rgb[0];
		float sg = r_newrefdef.lightstyles[surf->styles[maps]].rgb[1];
		float sb = r_newrefdef.lightstyles[surf->styles[maps]].rgb[2];
		byte *blk = base + maps * smax * tmax * 3;
		idx00 = (y0 * smax + x0) * 3;
		idx10 = (y0 * smax + x1) * 3;
		idx01 = (y1 * smax + x0) * 3;
		idx11 = (y1 * smax + x1) * 3;
		lm[0] += ((blk[idx00] * (1 - fracs) + blk[idx10] * fracs) * (1 - fract)
			+ (blk[idx01] * (1 - fracs) + blk[idx11] * fracs) * fract) * sr;
		lm[1] += ((blk[idx00 + 1] * (1 - fracs) + blk[idx10 + 1] * fracs) * (1 - fract)
			+ (blk[idx01 + 1] * (1 - fracs) + blk[idx11 + 1] * fracs) * fract) * sg;
		lm[2] += ((blk[idx00 + 2] * (1 - fracs) + blk[idx10 + 2] * fracs) * (1 - fract)
			+ (blk[idx01 + 2] * (1 - fracs) + blk[idx11 + 2] * fracs) * fract) * sb;
	}
	{
		float scale = gl_modulate->value * ONEDIV255 * 1.55f;
		if (dl_lightscale && dl_lightscale->value > 0.1f)
			scale *= dl_lightscale->value;
		VectorScale(lm, scale, lm);
	}
}

static void DL_CosineDir(const vec3_t n, unsigned *rng, vec3_t out)
{
	vec3_t t, b;
	float u, v, r, phi, x, y, z;

	if (fabsf(n[2]) < 0.9f) {
		t[0] = n[1]; t[1] = -n[0]; t[2] = 0.0f;
	} else {
		t[0] = 0.0f; t[1] = n[2]; t[2] = -n[1];
	}
	VectorNormalize(t);
	CrossProduct(n, t, b);
	u = DL_Frand(rng);
	v = DL_Frand(rng);
	r = sqrtf(u);
	phi = v * 6.28318530718f;
	x = r * cosf(phi);
	y = r * sinf(phi);
	z = sqrtf(1.0f - u);
	out[0] = t[0] * x + b[0] * y + n[0] * z;
	out[1] = t[1] * x + b[1] * y + n[1] * z;
	out[2] = t[2] * x + b[2] * y + n[2] * z;
}

static void DL_PolyStats(const msurface_t *surf, vec3_t center, float *area)
{
	const glpoly_t *poly = surf->polys;
	const float *v0, *v1, *v2;
	vec3_t acc, e1, e2, cr;
	int i, n;

	VectorClear(acc);
	*area = 0.0f;
	if (!poly || poly->numverts < 3)
		return;

	n = poly->numverts;
	v0 = &poly->verts[0][0];
	for (i = 0; i < n; i++) {
		const float *v = v0 + i * VERTEXSIZE;
		VectorAdd(acc, v, acc);
	}
	VectorScale(acc, 1.0f / (float)n, center);

	for (i = 1; i < n - 1; i++) {
		v1 = v0 + i * VERTEXSIZE;
		v2 = v0 + (i + 1) * VERTEXSIZE;
		VectorSubtract(v1, v0, e1);
		VectorSubtract(v2, v0, e2);
		CrossProduct(e1, e2, cr);
		*area += 0.5f * VectorLength(cr);
	}
}

static void DL_RandomPolyPoint(const msurface_t *surf, unsigned *rng, vec3_t out)
{
	const glpoly_t *poly = surf->polys;
	const float *v0, *v1, *v2;
	int n, tri;
	float u, v, w;

	if (!poly || poly->numverts < 3) {
		VectorClear(out);
		return;
	}
	n = poly->numverts;
	tri = (int)(DL_Frand(rng) * (float)(n - 2));
	if (tri < 0)
		tri = 0;
	if (tri > n - 3)
		tri = n - 3;
	v0 = &poly->verts[0][0];
	v1 = v0 + (tri + 1) * VERTEXSIZE;
	v2 = v0 + (tri + 2) * VERTEXSIZE;
	u = DL_Frand(rng);
	v = DL_Frand(rng);
	if (u + v > 1.0f) {
		u = 1.0f - u;
		v = 1.0f - v;
	}
	w = 1.0f - u - v;
	out[0] = v0[0] * w + v1[0] * u + v2[0] * v;
	out[1] = v0[1] * w + v1[1] * u + v2[1] * v;
	out[2] = v0[2] * w + v1[2] * u + v2[2] * v;
}

static void DL_CollectLights(void)
{
	int i;
	vec3_t albedo;

	dl_num_lights = 0;
	dl_num_skylights = 0;
	dl_light_sum = 0.0f;
	dl_light_world = r_worldmodel;
	if (!r_worldmodel)
		return;

	for (i = 0; i < r_worldmodel->numsurfaces; i++) {
		msurface_t *s = r_worldmodel->surfaces + i;
		dl_light_t *L;
		float lum, intensity, area;
		vec3_t center;

		if (!s->texinfo || !s->polys)
			continue;

		if (s->texinfo->flags & SURF_SKY) {
			float half0, half1;
			if (dl_num_skylights >= DL_MAX_LIGHTS)
				continue;
			DL_PolyStats(s, center, &area);
			if (area < 8.0f)
				continue;
			/* Drop giant outdoor sky shells; keep windows / shafts. */
			half0 = s->extents[0] * 0.5f;
			half1 = s->extents[1] * 0.5f;
			if (half0 > 160.0f || half1 > 160.0f || area > 48000.0f)
				continue;
			if (half0 < 4.0f && half1 < 4.0f)
				continue;
			L = &dl_skylights[dl_num_skylights++];
			L->surf = s;
			VectorCopy(center, L->center);
			L->area = area;
			L->emit[0] = 4.5f;
			L->emit[1] = 4.1f;
			L->emit[2] = 3.4f;
			L->weight = area;
			continue;
		}

		/* Skip water/warp — bluwter is SURF_LIGHT but flooded the whole bake. */
		if (s->texinfo->flags & (SURF_WARP | SURF_TRANS33 | SURF_TRANS66 | SURF_SKY | SURF_NODRAW))
			continue;
		if (!(s->texinfo->flags & SURF_LIGHT))
			continue;
		if (dl_num_lights >= DL_MAX_LIGHTS)
			continue;

		L = &dl_lights[dl_num_lights];
		L->surf = s;
		DL_PolyStats(s, L->center, &L->area);
		if (L->area < 1.0f)
			continue;
		if (L->area > 2500.0f)
			continue;

		DL_SampleTexture(s, L->center, albedo);
		/* BSP light values are huge (5k–20k); map into a usable emit range */
		intensity = s->texinfo->value * 0.012f;
		if (intensity < 5.0f)
			intensity = 5.0f;
		if (intensity > 64.0f)
			intensity = 64.0f;
		VectorScale(albedo, intensity, L->emit);
		/* Keep fixture color but lift blue so they don't read as evening lamps */
		L->emit[1] *= 1.05f;
		L->emit[2] *= 1.25f;
		lum = L->emit[0] * 0.3f + L->emit[1] * 0.55f + L->emit[2] * 0.15f;
		L->weight = lum * L->area;
		if (L->weight < 0.01f)
			L->weight = 0.01f;
		dl_light_sum += L->weight;
		dl_num_lights++;
	}
	if (dl_log && dl_log->integer)
		DL_RunLog("dynlight: collected %i emissive lights, %i sky portals\n",
			dl_num_lights, dl_num_skylights);
}

static void DL_Dlights(const dl_hit_t *hit, vec3_t out)
{
	int i;
	dlight_t *dl;
	vec3_t toL, origin;
	float dist, ndotl, att, tmax;

	VectorClear(out);
	VectorMA(hit->pos, DL_EPS, hit->normal, origin);

	for (i = 0, dl = r_newrefdef.dlights; i < r_newrefdef.num_dlights; i++, dl++) {
		VectorSubtract(dl->origin, hit->pos, toL);
		dist = VectorNormalize(toL);
		if (dist < 1.0f || dist > dl->intensity)
			continue;
		ndotl = DotProduct(hit->normal, toL);
		if (ndotl <= 0.0f)
			continue;
		tmax = dist;
		if (DL_Occluded(origin, toL, tmax))
			continue;
		att = 1.0f - dist / dl->intensity;
		att = att * att * ndotl;
		VectorMA(out, att, dl->color, out);
	}
}

static void DL_NEE(const dl_hit_t *hit, unsigned *rng, vec3_t out)
{
	dl_light_t *L;
	vec3_t toL, origin, ln;
	float dist, ndotl, ldot, pdf, pick, w, att;
	int i;

	VectorClear(out);
	if (dl_num_lights < 1 || dl_light_sum <= 0.0f)
		return;

	pick = DL_Frand(rng) * dl_light_sum;
	w = 0.0f;
	L = &dl_lights[0];
	for (i = 0; i < dl_num_lights; i++) {
		w += dl_lights[i].weight;
		if (pick <= w) {
			L = &dl_lights[i];
			break;
		}
	}

	if (L->surf == hit->surf)
		return;

	VectorMA(hit->pos, DL_EPS, hit->normal, origin);
	VectorSubtract(L->center, hit->pos, toL);
	dist = VectorNormalize(toL);
	if (dist < 2.0f)
		return;
	ndotl = DotProduct(hit->normal, toL);
	if (ndotl <= 0.0f)
		return;

	DL_SurfNormal(L->surf, ln);
	ldot = -DotProduct(ln, toL);
	if (ldot < 0.0f)
		ldot = 0.0f;

	if (DL_Occluded(origin, toL, dist))
		return;

	pdf = L->weight / dl_light_sum;
	if (pdf < 1e-6f)
		return;
	att = (ndotl * ldot * L->area) / (dist * dist * pdf);
	att *= 0.55f;
	out[0] = L->emit[0] * att;
	out[1] = L->emit[1] * att;
	out[2] = L->emit[2] * att;
}

static void DL_SkyNEE(const dl_hit_t *hit, unsigned *rng, vec3_t out)
{
	vec3_t origin, dir, sky, target, toL, ln;
	dl_hit_t h;
	float ndotl, dist, gain, ldot;
	dl_light_t *L;

	VectorClear(out);
	gain = (dl_skylight && dl_skylight->value > 0.0f) ? dl_skylight->value : 0.0f;
	if (gain <= 0.01f)
		return;

	VectorMA(hit->pos, DL_EPS * 2.0f, hit->normal, origin);

	DL_SunDir(dir);
	dir[0] += (DL_Frand(rng) - 0.5f) * 0.06f;
	dir[1] += (DL_Frand(rng) - 0.5f) * 0.06f;
	VectorNormalize(dir);
	ndotl = DotProduct(hit->normal, dir);
	if (ndotl > 0.02f) {
		if (!DL_Trace(origin, dir, 0.0f, DL_MAX_DIST, &h) || h.sky) {
			DL_SkyColor(dir, sky);
			VectorMA(out, ndotl * gain * 2.2f, sky, out);
		}
	}

	if (dl_num_skylights > 0) {
		L = &dl_skylights[(int)(DL_Frand(rng) * (float)dl_num_skylights) % dl_num_skylights];
		DL_RandomPolyPoint(L->surf, rng, target);
		VectorSubtract(target, hit->pos, toL);
		dist = VectorNormalize(toL);
		ndotl = DotProduct(hit->normal, toL);
		if (dist > 4.0f && ndotl > 0.02f) {
			DL_SurfNormal(L->surf, ln);
			ldot = -DotProduct(ln, toL);
			if (ldot < 0.05f)
				ldot = 0.05f;
			if (!DL_Trace(origin, toL, 0.0f, dist + 8.0f, &h) || h.sky) {
				DL_SkyColor(toL, sky);
				VectorMA(out, ndotl * ldot * gain * 1.4f, sky, out);
			}
		}
	}
}

static void DL_Shade(const dl_ray_t *ray, const dl_hit_t *hit, unsigned *rng, int bounce, vec3_t color);

static void DL_ReflectDir(const vec3_t in, const vec3_t n, unsigned *rng, float rough, vec3_t out)
{
	vec3_t r, t, b;
	float ndoti, x, y;

	ndoti = DotProduct(in, n);
	VectorMA(in, -2.0f * ndoti, n, r);
	VectorNormalize(r);
	if (rough < 0.01f) {
		VectorCopy(r, out);
		return;
	}
	if (fabsf(r[2]) < 0.9f) {
		t[0] = r[1]; t[1] = -r[0]; t[2] = 0.0f;
	} else {
		t[0] = 0.0f; t[1] = r[2]; t[2] = -r[1];
	}
	VectorNormalize(t);
	CrossProduct(r, t, b);
	x = (DL_Frand(rng) * 2.0f - 1.0f) * rough;
	y = (DL_Frand(rng) * 2.0f - 1.0f) * rough;
	out[0] = r[0] + t[0] * x + b[0] * y;
	out[1] = r[1] + t[1] * x + b[1] * y;
	out[2] = r[2] + t[2] * x + b[2] * y;
	VectorNormalize(out);
	if (DotProduct(out, n) < 0.02f)
		VectorCopy(r, out);
}

static void DL_Glossy(const dl_ray_t *ray, const dl_hit_t *hit, unsigned *rng, vec3_t spec)
{
	dl_ray_t r2;
	dl_hit_t h2;

	VectorClear(spec);
	VectorMA(hit->pos, DL_EPS * 2.0f, hit->normal, r2.origin);
	DL_ReflectDir(ray->dir, hit->normal, rng, 0.16f, r2.dir);
	if (DotProduct(r2.dir, hit->normal) < 0.01f)
		return;
	if (!DL_Trace(r2.origin, r2.dir, 0.0f, DL_MAX_DIST, &h2) || h2.sky)
		DL_SkyColor(r2.dir, spec);
	else
		DL_Shade(&r2, &h2, rng, 0, spec);
}

static void DL_Bounce(const dl_hit_t *hit, unsigned *rng, int bounce, vec3_t gi)
{
	/* bounce may land on brush or entity */
	dl_ray_t ray2;
	dl_hit_t hit2;
	vec3_t col;

	VectorClear(gi);
	if (bounce <= 0)
		return;

	VectorMA(hit->pos, DL_EPS, hit->normal, ray2.origin);
	DL_CosineDir(hit->normal, rng, ray2.dir);
	if (!DL_Trace(ray2.origin, ray2.dir, 0.0f, DL_MAX_DIST, &hit2)) {
		DL_SkyColor(ray2.dir, gi);
		return;
	}
	if (hit2.sky) {
		DL_SkyColor(ray2.dir, gi);
		return;
	}
	DL_Shade(&ray2, &hit2, rng, bounce - 1, col);
	VectorCopy(col, gi);
}

static void DL_ShadeEntity(const dl_ray_t *ray, const dl_hit_t *hit, unsigned *rng, int bounce, vec3_t color)
{
	vec3_t lighting, dl, nee, gi;
	const dl_ent_t *e = hit->ent;

	VectorClear(lighting);
	DL_Dlights(hit, dl);
	VectorAdd(lighting, dl, lighting);
	DL_NEE(hit, rng, nee);
	VectorMA(lighting, 0.75f, nee, lighting);
	DL_SkyNEE(hit, rng, gi);
	VectorMA(lighting, 0.85f, gi, lighting);
	lighting[0] += 0.12f;
	lighting[1] += 0.12f;
	lighting[2] += 0.13f;
	if (dl_bounces->integer > 0 && bounce > 0) {
		DL_Bounce(hit, rng, 1, gi);
		lighting[0] += gi[0] * 0.55f;
		lighting[1] += gi[1] * 0.55f;
		lighting[2] += gi[2] * 0.55f;
	}
	color[0] = e->albedo[0] * lighting[0];
	color[1] = e->albedo[1] * lighting[1];
	color[2] = e->albedo[2] * lighting[2];
	(void)ray;
}

static void DL_Shade(const dl_ray_t *ray, const dl_hit_t *hit, unsigned *rng, int bounce, vec3_t color)
{
	vec3_t albedo, lighting, dl, nee, gi, emit;
	int flags;
	float emitScale;
	qboolean primaryHit;

	if (hit->sky) {
		DL_SkyColor(ray->dir, color);
		return;
	}
	if (hit->is_entity && hit->ent) {
		DL_ShadeEntity(ray, hit, rng, bounce, color);
		return;
	}
	if (!hit->surf || !hit->surf->texinfo) {
		VectorSet(color, 0.15f, 0.15f, 0.16f);
		return;
	}

	flags = hit->surf->texinfo->flags;
	DL_SampleTexture(hit->surf, hit->pos, albedo);

	if (flags & SURF_WARP && bounce >= 0) {
		dl_ray_t r2;
		dl_hit_t h2;
		vec3_t refl, water;
		float ndoti;

		ndoti = DotProduct(ray->dir, hit->normal);
		VectorMA(ray->dir, -2.0f * ndoti, hit->normal, r2.dir);
		VectorNormalize(r2.dir);
		VectorMA(hit->pos, DL_EPS, hit->normal, r2.origin);
		if (DL_Trace(r2.origin, r2.dir, 0.0f, DL_MAX_DIST, &h2))
			DL_Shade(&r2, &h2, rng, bounce - 1, refl);
		else
			DL_SkyColor(r2.dir, refl);
		water[0] = albedo[0] * 0.25f + refl[0] * 0.75f;
		water[1] = albedo[1] * 0.28f + refl[1] * 0.72f;
		water[2] = albedo[2] * 0.35f + refl[2] * 0.65f;
		VectorCopy(water, color);
		return;
	}

	VectorClear(lighting);
	primaryHit = (bounce >= dl_bounces->integer);
	{
		if (dl_mode->integer <= 1) {
			/* lightmaps + hybrid raytracing reflection rays */
			DL_SampleLightmap(hit->surf, hit->pos, lighting);
			DL_Dlights(hit, dl);
			VectorAdd(lighting, dl, lighting);
			if (primaryHit) {
				DL_NEE(hit, rng, nee);
				VectorMA(lighting, 0.85f, nee, lighting);
				DL_SkyNEE(hit, rng, gi);
				VectorAdd(lighting, gi, lighting);
			}
			if (dl_bounces->integer > 0 && bounce > 0) {
				DL_Bounce(hit, rng, 1, gi);
				lighting[0] += gi[0] * 0.72f;
				lighting[1] += gi[1] * 0.72f;
				lighting[2] += gi[2] * 0.72f;
			}
			lighting[0] += 0.08f;
			lighting[1] += 0.08f;
			lighting[2] += 0.09f;
		} else {
			if (primaryHit) {
				DL_NEE(hit, rng, nee);
				DL_SkyNEE(hit, rng, gi);
				VectorAdd(nee, gi, lighting);
			}
			DL_Dlights(hit, dl);
			VectorAdd(lighting, dl, lighting);
			lighting[0] += 0.06f;
			lighting[1] += 0.06f;
			lighting[2] += 0.07f;
			if (dl_bounces->integer > 0 && bounce > 0) {
				DL_Bounce(hit, rng, 1, gi);
				lighting[0] += gi[0];
				lighting[1] += gi[1];
				lighting[2] += gi[2];
			}
		}
	}

	if (flags & SURF_LIGHT) {
		emitScale = hit->surf->texinfo->value * 0.008f;
		if (emitScale < 1.0f)
			emitScale = 1.0f;
		VectorScale(albedo, emitScale, emit);
		VectorAdd(lighting, emit, lighting);
	}

	color[0] = albedo[0] * lighting[0];
	color[1] = albedo[1] * lighting[1];
	color[2] = albedo[2] * lighting[2];

	if (primaryHit && dl_reflect && dl_reflect->value > 0.01f
		&& !(flags & (SURF_SKY | SURF_NODRAW))) {
		vec3_t spec;
		float nv, fresnel, mix, gain, oneMinus;

		gain = dl_reflect->value;
		if (gain > 1.0f)
			gain = 1.0f;
		nv = -DotProduct(ray->dir, hit->normal);
		if (nv < 0.0f) nv = 0.0f;
		if (nv > 1.0f) nv = 1.0f;
		oneMinus = 1.0f - nv;
		fresnel = 0.08f + 0.92f * oneMinus * oneMinus * oneMinus * oneMinus * oneMinus;
		mix = gain * (0.28f + 0.72f * fresnel);
		if (mix > 0.82f)
			mix = 0.82f;
		DL_Glossy(ray, hit, rng, spec);
		color[0] = color[0] * (1.0f - mix * 0.55f) + spec[0] * (0.40f + 0.60f * albedo[0]) * mix;
		color[1] = color[1] * (1.0f - mix * 0.55f) + spec[1] * (0.40f + 0.60f * albedo[1]) * mix;
		color[2] = color[2] * (1.0f - mix * 0.55f) + spec[2] * (0.40f + 0.60f * albedo[2]) * mix;
	}
}

static void DL_Primary(int x, int y, unsigned *rng, vec3_t color, float *zeye)
{
	dl_ray_t ray;
	dl_hit_t hit;
	float nx, ny;

	nx = (2.0f * ((float)x + DL_Frand(rng)) / (float)dl_w - 1.0f) * dl_tanx;
	ny = (1.0f - 2.0f * ((float)y + DL_Frand(rng)) / (float)dl_h) * dl_tany;

	ray.origin[0] = r_origin[0];
	ray.origin[1] = r_origin[1];
	ray.origin[2] = r_origin[2];
	/* viewAxis[1] is left in this engine; the GL view matrix uses -axis[1]. */
	ray.dir[0] = viewAxis[0][0] - viewAxis[1][0] * nx + viewAxis[2][0] * ny;
	ray.dir[1] = viewAxis[0][1] - viewAxis[1][1] * nx + viewAxis[2][1] * ny;
	ray.dir[2] = viewAxis[0][2] - viewAxis[1][2] * nx + viewAxis[2][2] * ny;
	VectorNormalize(ray.dir);

	*zeye = skybox_farz;
	if (!DL_Trace(ray.origin, ray.dir, 0.0f, DL_MAX_DIST, &hit)) {
		__sync_fetch_and_add(&dl_stat_miss, 1);
		DL_SkyColor(ray.dir, color);
		return;
	}
	if (hit.sky)
		__sync_fetch_and_add(&dl_stat_sky, 1);
	else
		__sync_fetch_and_add(&dl_stat_hit, 1);
	{
		vec3_t delta;
		float z;
		VectorSubtract(hit.pos, r_origin, delta);
		z = DotProduct(delta, viewAxis[0]);
		if (z > 4.0f)
			*zeye = z;
	}
	DL_Shade(&ray, &hit, rng, dl_bounces->integer, color);
}

static void DL_PrimaryReflect(int x, int y, unsigned *rng, vec3_t color, float *alpha)
{
	dl_ray_t ray;
	dl_hit_t hit;
	float nx, ny, up;

	VectorClear(color);
	*alpha = 0.0f;

	nx = (2.0f * ((float)x + 0.5f) / (float)dl_w - 1.0f) * dl_tanx;
	ny = (1.0f - 2.0f * ((float)y + 0.5f) / (float)dl_h) * dl_tany;
	ray.origin[0] = r_origin[0];
	ray.origin[1] = r_origin[1];
	ray.origin[2] = r_origin[2];
	ray.dir[0] = viewAxis[0][0] - viewAxis[1][0] * nx + viewAxis[2][0] * ny;
	ray.dir[1] = viewAxis[0][1] - viewAxis[1][1] * nx + viewAxis[2][1] * ny;
	ray.dir[2] = viewAxis[0][2] - viewAxis[1][2] * nx + viewAxis[2][2] * ny;
	VectorNormalize(ray.dir);

	if (!DL_Trace(ray.origin, ray.dir, 0.0f, DL_MAX_DIST, &hit) || hit.sky || hit.is_entity)
		return;
	if (!hit.surf || !hit.surf->texinfo)
		return;

	{
		int flags = hit.surf->texinfo->flags;
		/* Water always reflects (entities included via DL_Trace). */
		if (flags & SURF_WARP) {
			DL_Shade(&ray, &hit, rng, dl_bounces->integer, color);
			*alpha = 0.65f;
			return;
		}
		/*
		 * Glossy overlay only on mostly-upward floors, and only when
		 * dl_reflect is meaningful — applying it to every wall caused
		 * fullscreen sparkle noise.
		 */
		up = hit.normal[2];
		if (hit.surf->flags & SURF_PLANEBACK)
			up = -up;
		if (up > 0.55f && !(flags & (SURF_SKY | SURF_NODRAW))) {
			vec3_t spec, albedo;
			float nv, fresnel, mix, gain, oneMinus;

			gain = (dl_reflect) ? dl_reflect->value : 0.0f;
			if (dl_mode && dl_mode->integer == 1 && gain < 0.35f)
				gain = 0.35f; /* hybrid default */
			if (gain < 0.05f)
				return;
			if (gain > 1.0f)
				gain = 1.0f;
			nv = -DotProduct(ray.dir, hit.normal);
			if (nv < 0.0f) nv = 0.0f;
			if (nv > 1.0f) nv = 1.0f;
			oneMinus = 1.0f - nv;
			fresnel = 0.04f + 0.96f * oneMinus * oneMinus * oneMinus * oneMinus * oneMinus;
			mix = gain * fresnel * 0.55f;
			if (mix < 0.02f)
				return;
			if (mix > 0.45f)
				mix = 0.45f;
			DL_SampleTexture(hit.surf, hit.pos, albedo);
			DL_Glossy(&ray, &hit, rng, spec);
			color[0] = spec[0] * (0.35f + 0.65f * albedo[0]);
			color[1] = spec[1] * (0.35f + 0.65f * albedo[1]);
			color[2] = spec[2] * (0.35f + 0.65f * albedo[2]);
			*alpha = mix;
		}
	}
}

static void *DL_Worker(void *arg)
{
	dl_job_t *job = (dl_job_t *)arg;
	int x, y;
	vec3_t color;
	unsigned seed = job->seed;

	for (y = job->y0; y < job->y1; y++) {
		for (x = 0; x < dl_w; x++) {
			int i = y * dl_w + x;
			float zeye = skybox_farz;
			if (job->mode == 1) {
				float alpha = 0.0f;
				DL_PrimaryReflect(x, y, &seed, color, &alpha);
				if (dl_frame_buf) {
					dl_frame_buf[i * 3 + 0] = color[0];
					dl_frame_buf[i * 3 + 1] = color[1];
					dl_frame_buf[i * 3 + 2] = color[2];
				}
				if (dl_zeye)
					dl_zeye[i] = alpha; /* reuse as alpha for reflection blit */
			} else {
				DL_Primary(x, y, &seed, color, &zeye);
				if (dl_frame_buf) {
					dl_frame_buf[i * 3 + 0] = color[0];
					dl_frame_buf[i * 3 + 1] = color[1];
					dl_frame_buf[i * 3 + 2] = color[2];
				}
				if (dl_zeye)
					dl_zeye[i] = zeye;
			}
		}
	}
	return NULL;
}

static void DL_EnsureBuffers(int w, int h)
{
	int size = w * h;
	if (w == dl_buf_w && h == dl_buf_h && dl_pixels && dl_accum_buf && dl_frame_buf && dl_zeye
		&& dl_refl_pixels)
		return;
	if (dl_pixels)
		Z_Free(dl_pixels);
	if (dl_accum_buf)
		Z_Free(dl_accum_buf);
	if (dl_frame_buf)
		Z_Free(dl_frame_buf);
	if (dl_zeye)
		Z_Free(dl_zeye);
	if (dl_refl_pixels)
		Z_Free(dl_refl_pixels);
	dl_pixels = Z_TagMalloc(size * 3, TAG_RENDER_IMAGE);
	dl_accum_buf = Z_TagMalloc(size * 3 * (int)sizeof(float), TAG_RENDER_IMAGE);
	dl_frame_buf = Z_TagMalloc(size * 3 * (int)sizeof(float), TAG_RENDER_IMAGE);
	dl_zeye = Z_TagMalloc(size * (int)sizeof(float), TAG_RENDER_IMAGE);
	dl_refl_pixels = Z_TagMalloc(size * 4, TAG_RENDER_IMAGE);
	memset(dl_pixels, 0, size * 3);
	memset(dl_accum_buf, 0, size * 3 * sizeof(float));
	memset(dl_frame_buf, 0, size * 3 * sizeof(float));
	memset(dl_zeye, 0, size * sizeof(float));
	memset(dl_refl_pixels, 0, size * 4);
	dl_buf_w = w;
	dl_buf_h = h;
	dl_buf_size = size;
	dl_first_frame = 1;
}

static void DL_TonemapBlit(float blend)
{
	int i, n = dl_w * dl_h;
	float keep = 1.0f - blend;
	float exposure = dl_exposure->value;
	int mode = dl_mode->integer;

	if (exposure < 0.1f)
		exposure = 0.1f;

	for (i = 0; i < n; i++) {
		float r = dl_frame_buf[i * 3 + 0];
		float g = dl_frame_buf[i * 3 + 1];
		float b = dl_frame_buf[i * 3 + 2];
		int ir, ig, ib;

		if (blend >= 0.999f) {
			dl_accum_buf[i * 3 + 0] = r;
			dl_accum_buf[i * 3 + 1] = g;
			dl_accum_buf[i * 3 + 2] = b;
		} else {
			r = dl_accum_buf[i * 3 + 0] = dl_accum_buf[i * 3 + 0] * keep + r * blend;
			g = dl_accum_buf[i * 3 + 1] = dl_accum_buf[i * 3 + 1] * keep + g * blend;
			b = dl_accum_buf[i * 3 + 2] = dl_accum_buf[i * 3 + 2] * keep + b * blend;
		}

		r *= exposure;
		g *= exposure;
		b *= exposure;
		if (mode >= 1) {
			/* path + hybrid overlay */
			r = r / (1.0f + r * 0.65f);
			g = g / (1.0f + g * 0.65f);
			b = b / (1.0f + b * 0.65f);
		} else {
			/* keep midtones bright; only compress blown highlights */
			if (r > 1.0f) r = 1.0f - 0.35f / r;
			if (g > 1.0f) g = 1.0f - 0.35f / g;
			if (b > 1.0f) b = 1.0f - 0.35f / b;
		}
		ir = (int)(r * 255.0f); clamp(ir, 0, 255);
		ig = (int)(g * 255.0f); clamp(ig, 0, 255);
		ib = (int)(b * 255.0f); clamp(ib, 0, 255);
		dl_pixels[i * 3 + 0] = (byte)ir;
		dl_pixels[i * 3 + 1] = (byte)ig;
		dl_pixels[i * 3 + 2] = (byte)ib;
	}
}

static void DL_DumpTGA(void)
{
	char path[MAX_OSPATH];
	FILE *f;
	byte header[18];
	int x, y;

	Com_sprintf(path, sizeof(path), "%s/dl_dump.tga", FS_Gamedir());
	f = fopen(path, "wb");
	if (!f) {
		Com_Printf("dynlight: could not write %s\n", path);
		return;
	}
	memset(header, 0, sizeof(header));
	header[2] = 2;
	header[12] = (byte)(dl_w & 255);
	header[13] = (byte)(dl_w >> 8);
	header[14] = (byte)(dl_h & 255);
	header[15] = (byte)(dl_h >> 8);
	header[16] = 24;
	fwrite(header, 1, 18, f);
	for (y = dl_h - 1; y >= 0; y--) {
		for (x = 0; x < dl_w; x++) {
			const byte *p = dl_pixels + (y * dl_w + x) * 3;
			byte bgr[3];
			bgr[0] = p[2];
			bgr[1] = p[1];
			bgr[2] = p[0];
			fwrite(bgr, 1, 3, f);
		}
	}
	fclose(f);
	Com_Printf("dynlight: wrote %s (%ix%i)\n", path, dl_w, dl_h);
}

static void DL_DrawQuadAlpha(float alpha)
{
	if (!dl_tex_ready) {
		qglGenTextures(1, &dl_texnum);
		dl_tex_ready = true;
	}

	GL_EnableMultitexture(false);
	GL_Bind(dl_texnum);
	qglTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
	qglTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
	qglTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP);
	qglTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP);
	qglTexImage2D(GL_TEXTURE_2D, 0, GL_RGB, dl_w, dl_h, 0, GL_RGB, GL_UNSIGNED_BYTE, dl_pixels);

	qglMatrixMode(GL_PROJECTION);
	qglPushMatrix();
	qglLoadIdentity();
	qglOrtho(0, r_newrefdef.width, r_newrefdef.height, 0, -99999, 99999);
	qglMatrixMode(GL_MODELVIEW);
	qglPushMatrix();
	qglLoadIdentity();

	qglDisable(GL_DEPTH_TEST);
	qglDisable(GL_CULL_FACE);
	qglDisable(GL_ALPHA_TEST);
	qglEnable(GL_TEXTURE_2D);
	if (alpha >= 0.999f) {
		qglDisable(GL_BLEND);
		GL_TexEnv(GL_REPLACE);
		qglColor4fv(colorWhite);
	} else {
		qglEnable(GL_BLEND);
		qglBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
		GL_TexEnv(GL_MODULATE);
		qglColor4f(1.0f, 1.0f, 1.0f, alpha);
	}

	qglBegin(GL_QUADS);
	qglTexCoord2f(0, 0);
	qglVertex2i(0, 0);
	qglTexCoord2f(1, 0);
	qglVertex2i(r_newrefdef.width, 0);
	qglTexCoord2f(1, 1);
	qglVertex2i(r_newrefdef.width, r_newrefdef.height);
	qglTexCoord2f(0, 1);
	qglVertex2i(0, r_newrefdef.height);
	qglEnd();

	qglColor4fv(colorWhite);
	qglBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
	qglDisable(GL_BLEND);
	qglEnable(GL_DEPTH_TEST);
	qglEnable(GL_CULL_FACE);

	qglMatrixMode(GL_PROJECTION);
	qglPopMatrix();
	qglMatrixMode(GL_MODELVIEW);
	qglPopMatrix();
}

static void DL_DrawQuad(void)
{
	DL_DrawQuadAlpha(1.0f);
}

static void DL_WriteDepth(void)
{
	int x, y;
	float zn = 4.0f;
	float zf = skybox_farz;
	float depth, a, b, sx, sy;

	if (!dl_zeye)
		return;
	if (zf < zn + 1.0f)
		zf = 4096.0f;
	depth = zf - zn;
	a = (zf + zn) / depth;
	b = (2.0f * zf * zn) / depth;
	sx = (float)r_newrefdef.width / (float)dl_w;
	sy = (float)r_newrefdef.height / (float)dl_h;

	qglMatrixMode(GL_PROJECTION);
	qglPushMatrix();
	qglLoadIdentity();
	qglOrtho(0, r_newrefdef.width, r_newrefdef.height, 0, -1, 1);
	qglMatrixMode(GL_MODELVIEW);
	qglPushMatrix();
	qglLoadIdentity();

	qglColorMask(GL_FALSE, GL_FALSE, GL_FALSE, GL_FALSE);
	qglDisable(GL_TEXTURE_2D);
	qglDisable(GL_BLEND);
	qglDisable(GL_CULL_FACE);
	qglDisable(GL_ALPHA_TEST);
	qglEnable(GL_DEPTH_TEST);
	qglDepthFunc(GL_ALWAYS);
	qglDepthMask(GL_TRUE);

	qglBegin(GL_QUADS);
	for (y = 0; y < dl_h; y++) {
		for (x = 0; x < dl_w; x++) {
			float z = dl_zeye[y * dl_w + x];
			float ndc, x0, y0, x1, y1;
			if (z < zn) z = zn;
			if (z > zf) z = zf;
			ndc = a - b / z;
			x0 = x * sx;
			y0 = y * sy;
			x1 = x0 + sx;
			y1 = y0 + sy;
			qglVertex3f(x0, y0, -ndc);
			qglVertex3f(x1, y0, -ndc);
			qglVertex3f(x1, y1, -ndc);
			qglVertex3f(x0, y1, -ndc);
		}
	}
	qglEnd();

	qglColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
	qglDepthFunc(GL_LEQUAL);
	qglEnable(GL_CULL_FACE);
	qglEnable(GL_TEXTURE_2D);

	qglMatrixMode(GL_PROJECTION);
	qglPopMatrix();
	qglMatrixMode(GL_MODELVIEW);
	qglPopMatrix();
}

static void DL_DrawEntities(void)
{
	if (!r_drawentities->integer)
		return;
	if (!dl_weapon_light->integer) {
		entity_t *saved = currententity;
		entity_t *ent, *lastE;

		lastE = r_newrefdef.entities + r_newrefdef.num_entities;
		for (ent = r_newrefdef.entities; ent != lastE; ent++) {
			if (ent->flags & RF_WEAPONMODEL)
				ent->flags |= RF_VIEWERMODEL;
		}
		R_DrawEntitiesOnList();
		for (ent = r_newrefdef.entities; ent != lastE; ent++) {
			if ((ent->flags & (RF_WEAPONMODEL | RF_VIEWERMODEL)) == (RF_WEAPONMODEL | RF_VIEWERMODEL))
				ent->flags &= ~RF_VIEWERMODEL;
		}
		currententity = saved;
		return;
	}
	R_DrawEntitiesOnList();
}

qboolean R_DynLightEnabled(void)
{
	return (dl_enable && dl_enable->integer
		&& r_worldmodel
		&& !(r_newrefdef.rdflags & RDF_NOWORLDMODEL));
}

qboolean R_DynLightActive(void)
{
	return R_DynLightEnabled();
}

qboolean R_DynLightPathMode(void)
{
	return false; /* path tracer removed */
}

static void DL_FreeSurfaceCaches(void)
{
	int i;

	if (!dl_light_world)
		return;
	for (i = 0; i < dl_light_world->numsurfaces; i++) {
		msurface_t *s = dl_light_world->surfaces + i;
		if (s->dl_light) {
			free(s->dl_light);
			s->dl_light = NULL;
			s->dl_light_size = 0;
			s->dl_dirty = 0;
			s->dl_baked = 0;
		}
		if (s->dl_reflect) {
			free(s->dl_reflect);
			s->dl_reflect = NULL;
			s->dl_reflect_size = 0;
			s->dl_reflect_dirty = 0;
			s->dl_reflect_baked = 0;
		}
	}
	/* Drop portal pointers into the freed/old worldmodel. */
	dl_num_lights = 0;
	dl_num_skylights = 0;
	dl_light_sum = 0.0f;
	dl_light_world = NULL;
}

static qboolean DL_ReflectEnabled(void)
{
	return (dl_reflect && dl_reflect->value >= 0.01f) ? true : false;
}

static qboolean DL_EnsureSurfCache(msurface_t *surf, int size)
{
	int i;
	float scale;

	if (surf->dl_light && surf->dl_light_size == size)
		return true;
	if (surf->dl_light)
		free(surf->dl_light);
	/* Use system malloc — zone TAG_RENDER_IMAGE runs out mid-map (~7k surfaces). */
	surf->dl_light = (float *)malloc((size_t)size * 3 * sizeof(float));
	if (!surf->dl_light) {
		surf->dl_light_size = 0;
		return false;
	}
	surf->dl_light_size = size;
	surf->dl_dirty = 0;
	surf->dl_baked = 0;

	/* Seed from baked style-0 samples so partial surfaces match stock lighting */
	scale = gl_modulate ? gl_modulate->value : 1.0f;
	if (surf->samples) {
		for (i = 0; i < size; i++) {
			surf->dl_light[i * 3 + 0] = surf->samples[i * 3 + 0] * scale;
			surf->dl_light[i * 3 + 1] = surf->samples[i * 3 + 1] * scale;
			surf->dl_light[i * 3 + 2] = surf->samples[i * 3 + 2] * scale;
		}
	} else {
		memset(surf->dl_light, 0, size * 3 * sizeof(float));
	}
	return true;
}

static qboolean DL_EnsureReflectCache(msurface_t *surf, int size)
{
	if (surf->dl_reflect && surf->dl_reflect_size == size)
		return true;
	if (surf->dl_reflect)
		free(surf->dl_reflect);
	surf->dl_reflect = (float *)malloc((size_t)size * 3 * sizeof(float));
	if (!surf->dl_reflect) {
		surf->dl_reflect_size = 0;
		return false;
	}
	surf->dl_reflect_size = size;
	surf->dl_reflect_dirty = 0;
	surf->dl_reflect_baked = 0;
	memset(surf->dl_reflect, 0, size * 3 * sizeof(float));
	return true;
}

static void DL_LuxelOrigin(const msurface_t *surf, int s, int t, vec3_t out)
{
	mtexinfo_t *tex = surf->texinfo;
	vec3_t facemid, normal;
	float area, starts, startt, mids, midt, ds, dt, len0, len1, dist;
	int i;

	DL_PolyStats(surf, facemid, &area);
	starts = (float)(surf->texturemins[0] + s * 16 + 8);
	startt = (float)(surf->texturemins[1] + t * 16 + 8);
	mids = DotProduct(facemid, tex->vecs[0]) + tex->vecs[0][3];
	midt = DotProduct(facemid, tex->vecs[1]) + tex->vecs[1][3];
	ds = starts - mids;
	dt = startt - midt;
	len0 = DotProduct(tex->vecs[0], tex->vecs[0]);
	len1 = DotProduct(tex->vecs[1], tex->vecs[1]);
	if (len0 < 1e-4f) len0 = 1.0f;
	if (len1 < 1e-4f) len1 = 1.0f;

	for (i = 0; i < 3; i++)
		out[i] = facemid[i] + tex->vecs[0][i] * (ds / len0) + tex->vecs[1][i] * (dt / len1);

	DL_SurfNormal(surf, normal);
	dist = DotProduct(out, surf->plane->normal) - surf->plane->dist;
	VectorMA(out, -dist, surf->plane->normal, out);
	VectorMA(out, DL_EPS * 2.0f, normal, out);
}

/*
 * True sky reach test (hit sky brush or controlled escape). Better than
 * DL_Occluded for roof holes — sky hits count as lit, not blocked.
 *
 * any_escape: SoftSunVis / sun-disk samples treat any BSP miss as open sky
 * (directional — won't wash sealed rooms). Ambient/portal samples only
 * accept upward escapes so sideways wall leaks stay dark.
 */
static qboolean DL_RayReachesSkyEx(const vec3_t o, const vec3_t d, float tmax, qboolean any_escape)
{
	dl_hit_t hit;

	if (!DL_Trace(o, d, DL_EPS, tmax, &hit)) {
		if (any_escape)
			return true;
		return d[2] > 0.55f;
	}
	return hit.sky;
}

static qboolean DL_RayReachesSky(const vec3_t o, const vec3_t d, float tmax)
{
	return DL_RayReachesSkyEx(o, d, tmax, false);
}

/*
 * Returns sky visibility 0..1, or <0 if this luxel has no sky influence
 * (deep indoor — leave stock bake alone).
 */
static float DL_SkyVisibility(const vec3_t luxelPos, const vec3_t normal)
{
	vec3_t origin, dir, sun;
	float vis = 0.0f, weight = 0.0f, w, dist;
	int i, n, used;
	int order[16];

	VectorMA(luxelPos, DL_EPS * 3.0f, normal, origin);

	/* Straight up — roof openings (upward escape only, not sideways leaks) */
	dir[0] = 0.0f; dir[1] = 0.0f; dir[2] = 1.0f;
	w = DotProduct(normal, dir);
	if (w > 0.02f) {
		weight += w * 2.0f;
		if (DL_RayReachesSkyEx(origin, dir, DL_MAX_DIST, false))
			vis += w * 2.0f;
	}

	/* Sun + fixed soft samples — any escape counts (directional sun disk) */
	DL_SunDir(sun);
	w = DotProduct(normal, sun);
	if (w > 0.05f) {
		weight += w * 3.0f;
		if (DL_RayReachesSkyEx(origin, sun, DL_MAX_DIST, true))
			vis += w * 3.0f;
	}
	{
		static const float jx[] = { 0.06f, -0.06f, 0.00f, 0.05f, -0.04f };
		static const float jy[] = { 0.00f, 0.00f, 0.06f, -0.05f, 0.04f };
		for (i = 0; i < 5; i++) {
			vec3_t s2;
			s2[0] = sun[0] + jx[i];
			s2[1] = sun[1] + jy[i];
			s2[2] = sun[2];
			VectorNormalize(s2);
			w = DotProduct(normal, s2);
			if (w <= 0.05f)
				continue;
			weight += w * 0.7f;
			if (DL_RayReachesSkyEx(origin, s2, DL_MAX_DIST, true))
				vis += w * 0.7f;
		}
	}

	/* Nearest sky portals (by distance²) */
	n = dl_num_skylights;
	used = 0;
	for (i = 0; i < n; i++) {
		vec3_t d;
		float d2;
		int k, placed = 0;
		VectorSubtract(dl_skylights[i].center, origin, d);
		d2 = DotProduct(d, d);
		if (d2 > 4000.0f * 4000.0f)
			continue;
		for (k = 0; k < used; k++) {
			vec3_t od;
			float od2;
			VectorSubtract(dl_skylights[order[k]].center, origin, od);
			od2 = DotProduct(od, od);
			if (d2 < od2) {
				int m;
				if (used < 8) used++;
				for (m = used - 1; m > k; m--)
					order[m] = order[m - 1];
				order[k] = i;
				placed = 1;
				break;
			}
		}
		if (!placed && used < 8)
			order[used++] = i;
	}
	for (i = 0; i < used; i++) {
		const dl_light_t *L = &dl_skylights[order[i]];
		vec3_t ln;
		if (!L->surf || !L->surf->plane)
			continue;
		if (r_worldmodel && (L->surf < r_worldmodel->surfaces ||
			L->surf >= r_worldmodel->surfaces + r_worldmodel->numsurfaces))
			continue;
		VectorSubtract(L->center, origin, dir);
		dist = VectorNormalize(dir);
		if (dist < 1.0f)
			continue;
		w = DotProduct(normal, dir);
		if (w <= 0.02f)
			continue;
		DL_SurfNormal(L->surf, ln);
		if (DotProduct(ln, dir) > 0.05f)
			continue;
		weight += w * 2.2f;
		if (DL_RayReachesSky(origin, dir, dist + 64.0f))
			vis += w * 2.2f;
	}

	if (weight < 1e-4f)
		return -1.0f;
	vis /= weight;
	if (vis < 0.0f) vis = 0.0f;
	if (vis > 1.0f) vis = 1.0f;
	return vis;
}

static float DL_EntityShadowFactor(const vec3_t luxelPos, const vec3_t normal)
{
	/*
	 * Never bake entity shadows into the progressive lightmap pass —
	 * player/monster OBBs created floor starbursts as surfaces locked in
	 * while the player stood on them. Runtime soft shadows can return later
	 * as a separate overlay; keep the cvar but no-op the bake path.
	 */
	(void)luxelPos;
	(void)normal;
	(void)dl_entity_shadows;
	return 1.0f;
}

/*
 * Soft sun visibility 0..1 — several jittered rays for penumbra instead of
 * a binary hard shadow (reduces stair-step / blotch artifacts).
 */
static float DL_SoftSunVis(const vec3_t luxelPos, const vec3_t normal)
{
	vec3_t origin, sun, d;
	float sum = 0.0f, wsum = 0.0f, w, nd;
	int i;
	/* Hard morning penumbra + elevated shaft sample (roof openings) */
	static const float jx[] = { 0.00f, 0.018f, -0.018f, 0.012f, -0.012f };
	static const float jy[] = { 0.00f, 0.014f, -0.014f, -0.012f, 0.012f };

	VectorMA(luxelPos, DL_EPS * 3.0f, normal, origin);
	DL_SunDir(sun);
	for (i = 0; i < 5; i++) {
		dl_hit_t hit;
		d[0] = sun[0] + jx[i];
		d[1] = sun[1] + jy[i];
		d[2] = sun[2];
		VectorNormalize(d);
		nd = DotProduct(normal, d);
		if (nd <= 0.02f)
			continue;
		w = nd * (i == 0 ? 5.0f : 1.0f);
		wsum += w;
		dl_stat_sun_rays++;
		if (!DL_Trace(origin, d, DL_EPS, DL_MAX_DIST, &hit)) {
			dl_stat_sun_esc++;
			sum += w;
		} else if (hit.sky) {
			dl_stat_sun_hit++;
			sum += w;
		}
	}
	/*
	 * Roof / cave shafts: straight-up and west-up. Without these, SoftSunVis
	 * only hits the sun disk angle and floors under openings stay black on F2.
	 */
	{
		static const float sx[] = { 0.00f, -0.35f, -0.55f };
		static const float sy[] = { 0.00f, -0.25f, -0.35f };
		static const float sz[] = { 1.00f, 0.90f, 0.75f };
		static const float sw[] = { 5.0f, 3.5f, 2.5f };
		for (i = 0; i < 3; i++) {
			dl_hit_t hit;
			d[0] = sx[i];
			d[1] = sy[i];
			d[2] = sz[i];
			VectorNormalize(d);
			nd = DotProduct(normal, d);
			if (nd <= 0.05f)
				continue;
			w = nd * sw[i];
			wsum += w;
			dl_stat_sun_rays++;
			if (!DL_Trace(origin, d, DL_EPS, DL_MAX_DIST, &hit)) {
				dl_stat_sun_esc++;
				sum += w;
			} else if (hit.sky) {
				dl_stat_sun_hit++;
				sum += w;
			}
		}
	}
	if (wsum < 1e-4f)
		return 0.0f;
	return sum / wsum;
}

/*
 * Deterministic local contribution from SURF_LIGHT panels / strips.
 * Nearest few emitters only (occlusion-tested) so bake stays fast.
 */
static void DL_LocalEmitLights(const vec3_t pos, const vec3_t normal, vec3_t out)
{
	vec3_t origin, toL, ln, lightPos;
	float dist, ndot, ldot, att, d2;
	int i, k, used = 0;
	int order[8];
	float order_d2[8];

	VectorClear(out);
	if (dl_num_lights < 1)
		return;

	VectorMA(pos, DL_EPS * 2.0f, normal, origin);

	for (i = 0; i < dl_num_lights; i++) {
		const dl_light_t *L = &dl_lights[i];
		int placed = 0;
		if (!L->surf || !L->surf->plane || !L->surf->texinfo)
			continue;
		VectorSubtract(L->center, pos, toL);
		d2 = DotProduct(toL, toL);
		if (d2 < 8.0f || d2 > 320.0f * 320.0f)
			continue;
		for (k = 0; k < used; k++) {
			if (d2 < order_d2[k]) {
				int m;
				if (used < 8)
					used++;
				for (m = used - 1; m > k; m--) {
					order[m] = order[m - 1];
					order_d2[m] = order_d2[m - 1];
				}
				order[k] = i;
				order_d2[k] = d2;
				placed = 1;
				break;
			}
		}
		if (!placed && used < 8) {
			order[used] = i;
			order_d2[used] = d2;
			used++;
		}
	}

	for (i = 0; i < used; i++) {
		const dl_light_t *L = &dl_lights[order[i]];
		dl_hit_t hit;
		float area, fall;
		int sample;
		vec3_t axis0, axis1, samplePos;
		DL_SurfNormal(L->surf, ln);
		VectorSet(axis0, L->surf->texinfo->vecs[0][0], L->surf->texinfo->vecs[0][1], L->surf->texinfo->vecs[0][2]);
		VectorSet(axis1, L->surf->texinfo->vecs[1][0], L->surf->texinfo->vecs[1][1], L->surf->texinfo->vecs[1][2]);
		VectorNormalize(axis0);
		VectorNormalize(axis1);
		for (sample = 0; sample < 3; sample++) {
			float o0 = (sample == 1) ? 0.0f : ((sample == 0) ? -12.0f : 12.0f);
			float o1 = (sample == 1) ? 0.0f : ((sample == 0) ? -8.0f : 8.0f);
			VectorCopy(L->center, samplePos);
			VectorMA(samplePos, o0, axis0, samplePos);
			VectorMA(samplePos, o1, axis1, samplePos);
			VectorMA(samplePos, 6.0f, ln, lightPos);
			VectorSubtract(lightPos, pos, toL);
			dist = VectorNormalize(toL);
			if (dist < 10.0f)
				dist = 10.0f;
			if (dist > 280.0f)
				continue;
			ndot = DotProduct(normal, toL);
			if (ndot <= 0.01f)
				continue;
			ldot = -DotProduct(ln, toL);
			if (ldot < 0.12f)
				ldot = 0.12f;
			/* Always occlusion-test — fixtures should pool, not flood */
			memset(&hit, 0, sizeof(hit));
			if (DL_Trace(origin, toL, DL_EPS, dist - 2.0f, &hit) && !hit.sky) {
				if (!(hit.surf && (hit.surf == L->surf ||
					(hit.surf->texinfo && (hit.surf->texinfo->flags & SURF_LIGHT)))))
					continue;
			}
			area = L->area;
			if (area > 500.0f)
				area = 500.0f;
			fall = 1.0f / (1.0f + dist * 0.035f + dist * dist * 0.00018f);
			att = ndot * ldot * area * fall * 9.0f;
			out[0] += L->emit[0] * att * 0.90f;
			out[1] += L->emit[1] * att * 1.00f;
			out[2] += L->emit[2] * att * 0.95f;
		}
	}
}

/*
 * Stable lightmap luxel shading — morning sky + stock bake + emissives.
 * Sky adds on top of qrad (does not crush wall lights). Soft sun penumbra.
 */
static void DL_ShadeLuxel(msurface_t *surf, int s, int t, vec3_t lighting)
{
	dl_hit_t hit;
	vec3_t baked, scol, sun, up, local;
	float mod, ent, vis, sunvis, gain, keep, skyadd, m;
	int smax, idx, maps;
	byte *lm;

	memset(&hit, 0, sizeof(hit));
	hit.hit = true;
	hit.surf = surf;
	DL_LuxelOrigin(surf, s, t, hit.pos);
	DL_SurfNormal(surf, hit.normal);

	smax = (surf->extents[0] >> 4) + 1;
	idx = (t * smax + s) * 3;
	mod = gl_modulate ? gl_modulate->value : 1.0f;

	VectorClear(baked);
	lm = surf->samples;
	for (maps = 0; maps < MAXLIGHTMAPS && surf->styles[maps] != 255; maps++) {
		float sr = r_newrefdef.lightstyles[surf->styles[maps]].rgb[0];
		float sg = r_newrefdef.lightstyles[surf->styles[maps]].rgb[1];
		float sb = r_newrefdef.lightstyles[surf->styles[maps]].rgb[2];
		byte *blk = lm + maps * smax * ((surf->extents[1] >> 4) + 1) * 3;
		baked[0] += blk[idx + 0] * sr * mod;
		baked[1] += blk[idx + 1] * sg * mod;
		baked[2] += blk[idx + 2] * sb * mod;
	}

	/*
	 * Padding luxels (lightmap grid extends past the poly) must use the
	 * same shade path as interior luxels — a stock-only early-out caused
	 * star/spike filter artifacts where padding met real luxels. Snap the
	 * sample point toward the poly center instead.
	 */
	{
		vec3_t onplane, center;
		float area;
		VectorCopy(hit.pos, onplane);
		VectorMA(onplane, -DL_EPS * 2.0f, hit.normal, onplane);
		if (!DL_PointInPoly(surf, onplane)) {
			DL_PolyStats(surf, center, &area);
			VectorCopy(center, hit.pos);
			VectorMA(hit.pos, DL_EPS * 2.0f, hit.normal, hit.pos);
		}
	}

	/* Debug stats only — lighting sculpt is stock keep + realtime dlights */
	vis = DL_SkyVisibility(hit.pos, hit.normal);
	if (vis < 0.0f)
		vis = 0.0f;
	sunvis = DL_SoftSunVis(hit.pos, hit.normal);
	if (sunvis < 0.0f)
		sunvis = 0.0f;
	dl_stat_luxels++;
	if (sunvis > 0.05f)
		dl_stat_luxel_sun++;
	ent = DL_EntityShadowFactor(hit.pos, hit.normal);
	DL_LocalEmitLights(hit.pos, hit.normal, local);

	/*
	 * Experiment: almost-black bake. All sculpting comes from realtime
	 * bullet-style dlights (colored fixtures + huge sun) in PushEmitDlights.
	 */
	{
		(void)gain;
		(void)skyadd;
		(void)scol;
		(void)sun;
		(void)up;
		/* True black base — only realtime dlights sculpt the scene */
		keep = 0.0f;
		VectorClear(lighting);
		(void)baked;
	}

	/* False-color debug for focus-room experiments */
	if (dl_debug && dl_debug->integer > 0) {
		float lm = local[0];
		if (local[1] > lm) lm = local[1];
		if (local[2] > lm) lm = local[2];
		if (dl_debug->integer == 1) {
			lighting[0] = sunvis * 255.0f * mod;
			lighting[1] = sunvis * 40.0f * mod;
			lighting[2] = sunvis * 40.0f * mod;
		} else if (dl_debug->integer == 2) {
			lighting[0] = vis * 40.0f * mod;
			lighting[1] = vis * 255.0f * mod;
			lighting[2] = vis * 40.0f * mod;
		} else {
			float t = lm / 120.0f;
			if (t > 1.0f) t = 1.0f;
			lighting[0] = t * 40.0f * mod;
			lighting[1] = t * 40.0f * mod;
			lighting[2] = t * 255.0f * mod;
		}
	}

	VectorScale(lighting, ent, lighting);

	m = lighting[0];
	if (lighting[1] > m) m = lighting[1];
	if (lighting[2] > m) m = lighting[2];
	if (m > 720.0f) {
		float sc = 720.0f / m;
		lighting[0] *= sc;
		lighting[1] *= sc;
		lighting[2] *= sc;
	}
}

/*
 * Stable env reflection for one luxel: trace along the surface normal
 * (view-independent) and shade whatever is seen. Floors get a bit more
 * strength than ceilings; walls still receive a visible bounce.
 */
static void DL_ShadeReflectLuxel(msurface_t *surf, int s, int t, vec3_t out)
{
	vec3_t pos, normal, color, albedo, lm;
	dl_hit_t hit;
	float gain, up, strength, emitScale;

	VectorClear(out);
	if (!DL_ReflectEnabled())
		return;

	DL_LuxelOrigin(surf, s, t, pos);
	DL_SurfNormal(surf, normal);

	gain = dl_reflect->value;
	if (gain > 1.0f)
		gain = 1.0f;
	up = normal[2];
	if (surf->flags & SURF_PLANEBACK)
		up = -up;
	if (up > 0.2f)
		strength = gain * (0.35f + 0.45f * up);	/* floors */
	else if (up < -0.2f)
		strength = gain * 0.18f;			/* ceilings */
	else
		strength = gain * 0.30f;			/* walls */
	if (strength < 0.01f)
		return;

	if (!DL_Trace(pos, normal, 0.0f, DL_MAX_DIST, &hit) || hit.sky) {
		DL_SkyColor(normal, color);
	} else if (hit.is_entity && hit.ent) {
		VectorScale(hit.ent->albedo, 0.55f, color);
	} else if (hit.surf && hit.surf->texinfo) {
		DL_SampleTexture(hit.surf, hit.pos, albedo);
		if (hit.surf->dl_light && hit.surf->dl_baked && hit.surf->dl_light_size > 0) {
			/* Prefer already-baked RT light when available */
			DL_SampleLightmap(hit.surf, hit.pos, lm);
		} else {
			DL_SampleLightmap(hit.surf, hit.pos, lm);
		}
		color[0] = albedo[0] * lm[0];
		color[1] = albedo[1] * lm[1];
		color[2] = albedo[2] * lm[2];
		if (hit.surf->texinfo->flags & SURF_LIGHT) {
			emitScale = hit.surf->texinfo->value * 0.008f;
			if (emitScale < 1.0f)
				emitScale = 1.0f;
			color[0] += albedo[0] * emitScale * 0.35f;
			color[1] += albedo[1] * emitScale * 0.35f;
			color[2] += albedo[2] * emitScale * 0.35f;
		}
	} else {
		VectorSet(color, 0.08f, 0.08f, 0.09f);
	}

	out[0] = color[0] * strength;
	out[1] = color[1] * strength;
	out[2] = color[2] * strength;
}

static qboolean DL_SurfNeedsBake(const msurface_t *surf);

/*
 * Upload through the same TMU/path the world renderer uses (unit 1).
 * Clear dl_dirty after upload — leaving it set re-uploaded every surface
 * every frame and stalled the first bake pass near the end.
 */
static void DL_UploadDirtyLightmaps(void)
{
	int i;
	unsigned temp[128 * 128];
	int uploaded = 0;

	if (!r_worldmodel || !gl_state.lightmap_textures)
		return;

	GL_EnableMultitexture(true);

	for (i = 0; i < r_worldmodel->numsurfaces; i++) {
		msurface_t *surf = r_worldmodel->surfaces + i;
		int smax, tmax;

		if (!surf->dl_dirty || !surf->dl_light || !surf->samples || !surf->dl_baked)
			continue;
		if (!surf->texinfo || (surf->texinfo->flags & (SURF_SKY | SURF_WARP | SURF_TRANS33 | SURF_TRANS66)))
			continue;

		smax = (surf->extents[0] >> 4) + 1;
		tmax = (surf->extents[1] >> 4) + 1;
		if (smax < 1 || tmax < 1 || smax * tmax > (int)(sizeof(temp) / 4))
			continue;

		R_BuildLightMap(surf, (byte *)temp, smax * 4);
		R_SetCacheState(surf);

		GL_MBind(1, gl_state.lightmap_textures + surf->lightmaptexturenum);
		qglTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
		qglTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
		qglTexSubImage2D(GL_TEXTURE_2D, 0,
			surf->light_s, surf->light_t,
			smax, tmax,
			GL_RGBA, GL_UNSIGNED_BYTE, temp);

		surf->dl_dirty = 0;
		uploaded++;
	}

	GL_SelectTexture(0);
	GL_EnableMultitexture(false);

	if (uploaded && r_speeds->integer)
		Com_Printf("dl lm uploaded %i surfaces\n", uploaded);
}

static byte dl_reflect_page_inited[MAX_LIGHTMAPS];

static void DL_ResetReflectAtlasPages(void)
{
	memset(dl_reflect_page_inited, 0, sizeof(dl_reflect_page_inited));
}

static void DL_EnsureReflectAtlasPage(int page)
{
	unsigned black[128 * 128];

	if (page < 0 || page >= MAX_LIGHTMAPS)
		return;
	if (!gl_state.reflectmap_textures)
		gl_state.reflectmap_textures = TEXNUM_REFLECTMAPS;
	if (dl_reflect_page_inited[page])
		return;

	memset(black, 0, sizeof(black));
	GL_Bind(gl_state.reflectmap_textures + page);
	qglTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
	qglTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
	qglTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, 128, 128, 0,
		GL_RGBA, GL_UNSIGNED_BYTE, black);
	dl_reflect_page_inited[page] = 1;
}

static void DL_UploadDirtyReflectmaps(void)
{
	int i;
	unsigned temp[128 * 128];
	int uploaded = 0;

	if (!DL_ReflectEnabled() || !r_worldmodel || !gl_state.lightmap_textures)
		return;
	if (!gl_state.reflectmap_textures)
		gl_state.reflectmap_textures = TEXNUM_REFLECTMAPS;

	for (i = 0; i < r_worldmodel->numsurfaces; i++) {
		msurface_t *surf = r_worldmodel->surfaces + i;
		int smax, tmax, s, t, size;
		const float *src;
		unsigned *dst;

		if (!surf->dl_reflect_dirty || !surf->dl_reflect || !surf->dl_reflect_baked)
			continue;
		if (!DL_SurfNeedsBake(surf))
			continue;

		smax = (surf->extents[0] >> 4) + 1;
		tmax = (surf->extents[1] >> 4) + 1;
		size = smax * tmax;
		if (smax < 1 || tmax < 1 || size > (int)(sizeof(temp) / 4))
			continue;
		if (surf->dl_reflect_size != size)
			continue;

		DL_EnsureReflectAtlasPage(surf->lightmaptexturenum);

		src = surf->dl_reflect;
		dst = temp;
		for (t = 0; t < tmax; t++) {
			for (s = 0; s < smax; s++, src += 3, dst++) {
				int r, g, b, a;
				float m;

				r = (int)(src[0] * (255.0f / 128.0f));
				g = (int)(src[1] * (255.0f / 128.0f));
				b = (int)(src[2] * (255.0f / 128.0f));
				if (r < 0) r = 0; if (r > 255) r = 255;
				if (g < 0) g = 0; if (g > 255) g = 255;
				if (b < 0) b = 0; if (b > 255) b = 255;
				m = src[0];
				if (src[1] > m) m = src[1];
				if (src[2] > m) m = src[2];
				a = (int)(m * (255.0f / 96.0f));
				if (a < 0) a = 0;
				if (a > 255) a = 255;
				*dst = (unsigned)r | ((unsigned)g << 8) | ((unsigned)b << 16) | ((unsigned)a << 24);
			}
		}

		GL_Bind(gl_state.reflectmap_textures + surf->lightmaptexturenum);
		qglTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
		qglTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
		qglTexSubImage2D(GL_TEXTURE_2D, 0,
			surf->light_s, surf->light_t,
			smax, tmax,
			GL_RGBA, GL_UNSIGNED_BYTE, temp);

		surf->dl_reflect_dirty = 0;
		uploaded++;
	}

	if (uploaded && r_speeds->integer)
		Com_Printf("dl reflect uploaded %i surfaces\n", uploaded);
}


/*
 * Padding luxels sit outside the poly; shading them at a snapped center
 * still leaves bilinear stars. Copy each out-of-poly luxel from the
 * nearest in-poly luxel so atlas filtering stays continuous.
 */
static void DL_FillPaddingLuxels(msurface_t *surf, int smax, int tmax)
{
	int s, t, ns, nt, best_s, best_t;
	float best_d, d;
	vec3_t pos, onplane;
	byte *inside;
	float *src, *dst;
	int size = smax * tmax;

	if (size < 1 || !surf->dl_light)
		return;
	inside = (byte *)malloc((size_t)size);
	if (!inside)
		return;
	memset(inside, 0, (size_t)size);

	{
		vec3_t n;
		DL_SurfNormal(surf, n);
		for (t = 0; t < tmax; t++) {
			for (s = 0; s < smax; s++) {
				DL_LuxelOrigin(surf, s, t, pos);
				VectorCopy(pos, onplane);
				VectorMA(onplane, -DL_EPS * 2.0f, n, onplane);
				if (DL_PointInPoly(surf, onplane))
					inside[t * smax + s] = 1;
			}
		}
	}

	for (t = 0; t < tmax; t++) {
		for (s = 0; s < smax; s++) {
			if (inside[t * smax + s])
				continue;
			best_d = 1e9f;
			best_s = s;
			best_t = t;
			for (nt = 0; nt < tmax; nt++) {
				for (ns = 0; ns < smax; ns++) {
					if (!inside[nt * smax + ns])
						continue;
					d = (float)((ns - s) * (ns - s) + (nt - t) * (nt - t));
					if (d < best_d) {
						best_d = d;
						best_s = ns;
						best_t = nt;
					}
				}
			}
			if (best_d >= 1e8f)
				continue;
			src = surf->dl_light + (best_t * smax + best_s) * 3;
			dst = surf->dl_light + (t * smax + s) * 3;
			dst[0] = src[0];
			dst[1] = src[1];
			dst[2] = src[2];
			if (surf->dl_reflect) {
				src = surf->dl_reflect + (best_t * smax + best_s) * 3;
				dst = surf->dl_reflect + (t * smax + s) * 3;
				dst[0] = src[0];
				dst[1] = src[1];
				dst[2] = src[2];
			}
		}
	}
	free(inside);
}

/*
 * Soften stair-step sky/shadow edges. Two 5x5 passes — mild 3x3 left
 * the wall bands unchanged in playtest.
 */
static void DL_BlurLightmap(msurface_t *surf, int smax, int tmax)
{
	int s, t, ns, nt, size, pass, rad;
	float *tmp, *src, *dst, *a, *b;
	float w, sum[3], wsum;

	size = smax * tmax;
	if (size < 2 || !surf->dl_light)
		return;
	tmp = (float *)malloc((size_t)size * 3 * sizeof(float));
	if (!tmp)
		return;

	rad = 2; /* 5x5 */
	a = surf->dl_light;
	b = tmp;
	for (pass = 0; pass < 2; pass++) {
		memcpy(b, a, (size_t)size * 3 * sizeof(float));
		for (t = 0; t < tmax; t++) {
			for (s = 0; s < smax; s++) {
				sum[0] = sum[1] = sum[2] = 0.0f;
				wsum = 0.0f;
				for (nt = t - rad; nt <= t + rad; nt++) {
					if (nt < 0 || nt >= tmax)
						continue;
					for (ns = s - rad; ns <= s + rad; ns++) {
						if (ns < 0 || ns >= smax)
							continue;
						w = 1.0f / (1.0f + (float)((ns - s) * (ns - s) + (nt - t) * (nt - t)));
						src = b + (nt * smax + ns) * 3;
						sum[0] += src[0] * w;
						sum[1] += src[1] * w;
						sum[2] += src[2] * w;
						wsum += w;
					}
				}
				dst = a + (t * smax + s) * 3;
				if (wsum > 0.0f) {
					dst[0] = sum[0] / wsum;
					dst[1] = sum[1] / wsum;
					dst[2] = sum[2] / wsum;
				}
			}
		}
	}
	free(tmp);
}

static void DL_BakeWholeSurface(msurface_t *surf)
{
	int smax, tmax, size, s, t;
	vec3_t sample;
	float *slot;
	qboolean do_reflect;

	smax = (surf->extents[0] >> 4) + 1;
	tmax = (surf->extents[1] >> 4) + 1;
	size = smax * tmax;
	if (size < 1 || !DL_EnsureSurfCache(surf, size))
		return;

	/* Skip reflect work on shadow-only rebakes (already have a reflect cache). */
	do_reflect = DL_ReflectEnabled() && !surf->dl_reflect_baked;
	if (do_reflect && !DL_EnsureReflectCache(surf, size))
		do_reflect = false;

	/*
	 * CPU sky-visibility luxel shade is the product look (hard window light).
	 * Metal BakeLuxels currently uses a different NEE model and is not used
	 * to replace this path; dl_gpu still builds the BVH for future kernels.
	 */
	for (t = 0; t < tmax; t++) {
		for (s = 0; s < smax; s++) {
			DL_ShadeLuxel(surf, s, t, sample);
			slot = surf->dl_light + (t * smax + s) * 3;
			slot[0] = sample[0];
			slot[1] = sample[1];
			slot[2] = sample[2];

			if (do_reflect) {
				DL_ShadeReflectLuxel(surf, s, t, sample);
				slot = surf->dl_reflect + (t * smax + s) * 3;
				slot[0] = sample[0];
				slot[1] = sample[1];
				slot[2] = sample[2];
			}
		}
	}
	DL_FillPaddingLuxels(surf, smax, tmax);
	DL_BlurLightmap(surf, smax, tmax);
	surf->dl_baked = 1;
	surf->dl_dirty = 1;
	if (do_reflect) {
		surf->dl_reflect_baked = 1;
		surf->dl_reflect_dirty = 1;
	} else if (!DL_ReflectEnabled()) {
		surf->dl_reflect_baked = 0;
		surf->dl_reflect_dirty = 0;
	}
}

static qboolean DL_SurfNeedsBake(const msurface_t *surf)
{
	if (!surf || !surf->samples || !surf->texinfo || !surf->polys)
		return false;
	if (surf->texinfo->flags & (SURF_SKY | SURF_WARP | SURF_TRANS33 | SURF_TRANS66 | SURF_NODRAW))
		return false;
	return true;
}

/* Focus-room experiment: only surfaces near the player are dynlight targets. */
static float DL_FocusRadius(void)
{
	if (!dl_focus || dl_focus->value <= 0.0f)
		return 0.0f;
	return dl_focus->value;
}

static qboolean DL_SurfInFocus(const msurface_t *surf)
{
	vec3_t center, delta;
	float area, r;

	r = DL_FocusRadius();
	if (r <= 0.0f)
		return true;
	if (!surf)
		return false;
	DL_PolyStats(surf, center, &area);
	VectorSubtract(center, r_origin, delta);
	return VectorLength(delta) <= r;
}

static qboolean DL_SurfBakeIncomplete(const msurface_t *surf)
{
	if (!DL_SurfNeedsBake(surf))
		return false;
	/* Outside focus: leave stock lightmaps alone (fast experiment loop). */
	if (!DL_SurfInFocus(surf))
		return false;
	/* Entering focus without a cache counts as incomplete. */
	if (!surf->dl_baked || !surf->dl_light)
		return true;
	if (DL_ReflectEnabled() && !surf->dl_reflect_baked)
		return true;
	return false;
}

static void DL_InvalidateLightmapBakes(void)
{
	int i;

	if (!r_worldmodel)
		return;
	for (i = 0; i < r_worldmodel->numsurfaces; i++) {
		msurface_t *s = r_worldmodel->surfaces + i;
		if (!DL_SurfInFocus(s)) {
			/* Keep stock; pretend done so pending/focus stay tiny. */
			s->dl_baked = 1;
			s->dl_dirty = 0;
			s->dl_reflect_baked = 1;
			s->dl_reflect_dirty = 0;
			continue;
		}
		s->dl_baked = 0;
		s->dl_dirty = 0;
		s->dl_reflect_baked = 0;
		s->dl_reflect_dirty = 0;
	}
	dl_lm_surf_cursor = 0;
	dl_lm_cursor = 0;
	dl_stat_sun_rays = dl_stat_sun_hit = dl_stat_sun_esc = 0;
	dl_stat_luxels = dl_stat_luxel_sun = 0;
	/* Focus mode never waits on a full-map pass. */
	dl_lm_fullpass_done = (DL_FocusRadius() > 0.0f) ? 1 : 0;
}

static void DL_InvalidateReflectBakes(void)
{
	int i;

	if (!r_worldmodel)
		return;
	for (i = 0; i < r_worldmodel->numsurfaces; i++) {
		msurface_t *s = r_worldmodel->surfaces + i;
		s->dl_reflect_baked = 0;
		s->dl_reflect_dirty = 0;
		/* Force surface through bake loop again for reflect pass */
		if (DL_SurfNeedsBake(s))
			s->dl_baked = 0;
	}
	dl_lm_surf_cursor = 0;
	/* Keep fullpass_done so loading plaque / R_DynLightPending stay clear;
	 * reflect rebuilds progressively in the background. */
}

static void DL_UpdateLightmaps(void)
{
	int i, budget, scale, baked_surfs, guard, pending;
	const int ALGO = 52; /* black bake; colored fixtures; sun capped for atlas */
	static float prev_reflect = -1.0f;
	static float prev_focus = -1.0f;
	static int prev_debug = -1;

	if (!r_worldmodel)
		return;

	if (dl_lm_algo != ALGO) {
		dl_lm_algo = ALGO;
		DL_InvalidateLightmapBakes();
		DL_RunLog("dynlight: rebaking lightmaps (algo %i, morning light)\n", ALGO);
	}

	/* Focus / debug experiment controls — rebake only the local slice */
	{
		float f = DL_FocusRadius();
		int d = dl_debug ? dl_debug->integer : 0;
		if (prev_focus < 0.0f) {
			prev_focus = f;
			prev_debug = d;
		} else if (fabsf(f - prev_focus) > 1.0f || d != prev_debug) {
			DL_InvalidateLightmapBakes();
			prev_focus = f;
			prev_debug = d;
			DL_RunLog("dynlight: focus=%.0f debug=%i — rebaking local slice\n", f, d);
		}
	}

	/*
	 * Focus follow: surfaces skipped as "done" while out of range stay stock.
	 * When the player walks into a new room, queue those for a real shade.
	 */
	if (DL_FocusRadius() > 0.0f) {
		static vec3_t focus_anchor;
		static int focus_anchor_init;
		vec3_t delta;
		float moved;
		if (!focus_anchor_init) {
			VectorCopy(r_origin, focus_anchor);
			focus_anchor_init = 1;
		}
		VectorSubtract(r_origin, focus_anchor, delta);
		moved = VectorLength(delta);
		if (moved > 96.0f) {
			int pulled = 0;
			VectorCopy(r_origin, focus_anchor);
			for (i = 0; i < r_worldmodel->numsurfaces; i++) {
				msurface_t *s = r_worldmodel->surfaces + i;
				if (!DL_SurfNeedsBake(s) || !DL_SurfInFocus(s))
					continue;
				if (s->dl_light && s->dl_baked)
					continue; /* already has a real focus bake */
				s->dl_baked = 0;
				pulled++;
			}
			if (pulled)
				DL_RunLog("dynlight: focus follow — queued %i surfaces\n", pulled);
		}
	}

	/* Turning reflections on/off or changing strength rebakes the layer */
	{
		float cur = DL_ReflectEnabled() ? dl_reflect->value : 0.0f;
		if (prev_reflect < 0.0f) {
			prev_reflect = cur;
		} else if (fabsf(cur - prev_reflect) > 0.01f) {
			if (cur >= 0.01f)
				DL_InvalidateReflectBakes();
			prev_reflect = cur;
			DL_RunLog("dynlight: reflect layer %s (%.2f)\n",
				cur >= 0.01f ? "enabled" : "disabled", cur);
		}
	}

	if (dl_light_world != r_worldmodel)
		DL_CollectLights();

	/* Moving casters: rebake nearby surfaces for wall shadows (only on real move).
	 * Match by nearest prior origin — entity list order / PVS membership is not
	 * stable. Unmatched (flicker in) must NOT dirty; only tracked locomotion. */
	if (dl_entity_shadows && dl_entity_shadows->integer && dl_lm_fullpass_done) {
		static vec3_t prev_ent_org[DL_MAX_ENTS];
		static int prev_ent_count;
		static byte prev_used[DL_MAX_ENTS];
		static int last_shadow_ms;
		int ei, si, marked = 0;
		int now = Sys_Milliseconds();
		vec3_t new_org[DL_MAX_ENTS];
		int new_count = 0;
		qboolean allow_dirty = (now - last_shadow_ms) >= 350;

		memset(prev_used, 0, sizeof(prev_used));
		for (ei = 0; ei < dl_num_ents && marked < 6; ei++) {
			const dl_ent_t *e = &dl_ents[ei];
			float mdist = 1e9f;
			int best = -1, pi;
			if (!e->valid) continue;
			for (pi = 0; pi < prev_ent_count; pi++) {
				vec3_t d;
				float dist;
				if (prev_used[pi]) continue;
				VectorSubtract(e->origin, prev_ent_org[pi], d);
				dist = VectorLength(d);
				if (dist < mdist) {
					mdist = dist;
					best = pi;
				}
			}
			if (best >= 0 && mdist < 64.0f) {
				prev_used[best] = 1;
			} else {
				/* New / PVS flicker — track only, no dirty. */
				if (new_count < DL_MAX_ENTS)
					VectorCopy(e->origin, new_org[new_count++]);
				continue;
			}
			if (!allow_dirty || mdist < 16.0f) {
				if (new_count < DL_MAX_ENTS)
					VectorCopy(e->origin, new_org[new_count++]);
				continue;
			}
			for (si = 0; si < r_worldmodel->numsurfaces && marked < 6; si++) {
				msurface_t *surf = r_worldmodel->surfaces + si;
				vec3_t center, d;
				float area, dist;
				if (!DL_SurfNeedsBake(surf) || !surf->dl_baked) continue;
				DL_PolyStats(surf, center, &area);
				VectorSubtract(center, e->origin, d);
				dist = VectorLength(d);
				if (dist < 140.0f) {
					/* Light only — keep reflect bake; shadows don't change it. */
					surf->dl_baked = 0;
					marked++;
				}
			}
			if (new_count < DL_MAX_ENTS)
				VectorCopy(e->origin, new_org[new_count++]);
		}
		if (marked > 0)
			last_shadow_ms = now;
		prev_ent_count = new_count;
		for (ei = 0; ei < new_count; ei++)
			VectorCopy(new_org[ei], prev_ent_org[ei]);
	}

	scale = dl_scale ? dl_scale->integer : 4;
	if (scale < 1) scale = 1;
	if (scale > 8) scale = 8;
	/* Aggressive nearby budget so the courtyard settles in seconds.
	 * First full pass uses a larger budget so loading can finish the map. */
	budget = 64 + (8 - scale) * 20;
	if (budget < 48) budget = 48;
	if (budget > 200) budget = 200;
	if (!dl_lm_fullpass_done) {
		budget *= 3;
		if (budget > 600) budget = 600;
	}

	baked_surfs = 0;
	guard = r_worldmodel->numsurfaces * 4 + 16;

	while (baked_surfs < budget && guard-- > 0) {
		msurface_t *surf;
		vec3_t center, delta;
		float area, dist;
		int smax, tmax, size;

		if (dl_lm_surf_cursor < 0 || dl_lm_surf_cursor >= r_worldmodel->numsurfaces)
			dl_lm_surf_cursor = 0;
		surf = r_worldmodel->surfaces + dl_lm_surf_cursor;
		dl_lm_surf_cursor++;

		if (!DL_SurfBakeIncomplete(surf))
			continue;

		DL_PolyStats(surf, center, &area);
		VectorSubtract(center, r_origin, delta);
		dist = VectorLength(delta);
		/* Focus mode: hard radius. Otherwise full pass then near preference. */
		if (DL_FocusRadius() > 0.0f) {
			if (dist > DL_FocusRadius())
				continue;
		} else if (dl_lm_fullpass_done && dist > 2200.0f && surf->visframe < r_framecount - 2) {
			continue;
		}

		smax = (surf->extents[0] >> 4) + 1;
		tmax = (surf->extents[1] >> 4) + 1;
		size = smax * tmax;
		/* Skip pathological luxel grids that would stall the frame. */
		if (size < 1 || size > 128 * 128) {
			surf->dl_baked = 1;
			surf->dl_reflect_baked = 1;
			continue;
		}
		DL_BakeWholeSurface(surf);
		/* If cache alloc failed, don't spin forever on this surface. */
		if (!surf->dl_baked) {
			surf->dl_baked = 1;
			surf->dl_reflect_baked = 1;
			continue;
		}
		surf->cached_light[0] = -999.0f;
		baked_surfs++;
	}

	DL_UploadDirtyLightmaps();
	DL_UploadDirtyReflectmaps();

	pending = 0;
	for (i = 0; i < r_worldmodel->numsurfaces; i++) {
		if (DL_SurfBakeIncomplete(r_worldmodel->surfaces + i))
			pending++;
	}
	if (!pending)
		dl_lm_fullpass_done = 1;

	{
		static int report_ms;
		static int no_progress;
		int now = Sys_Milliseconds();
		int bakeable = 0;

		if (baked_surfs == 0 && pending > 0 && !dl_lm_fullpass_done)
			no_progress++;
		else
			no_progress = 0;

		/* Unstick: seed remaining from stock samples and mark complete. */
		if (no_progress > 45) {
			int forced = 0;
			for (i = 0; i < r_worldmodel->numsurfaces; i++) {
				msurface_t *s = r_worldmodel->surfaces + i;
				int smax, tmax, size;
				if (!DL_SurfBakeIncomplete(s))
					continue;
				smax = (s->extents[0] >> 4) + 1;
				tmax = (s->extents[1] >> 4) + 1;
				size = smax * tmax;
				if (size >= 1 && size <= 128 * 128)
					DL_EnsureSurfCache(s, size);
				s->dl_baked = 1;
				s->dl_dirty = s->dl_light ? 1 : 0;
				if (!DL_ReflectEnabled())
					s->dl_reflect_baked = 1;
				forced++;
			}
			pending = 0;
			dl_lm_fullpass_done = 1;
			no_progress = 0;
			DL_RunLog("dl lm: force-finished %i stuck surfaces with stock lighting\n", forced);
		}

		for (i = 0; i < r_worldmodel->numsurfaces; i++) {
			msurface_t *s = r_worldmodel->surfaces + i;
			if (!DL_SurfNeedsBake(s))
				continue;
			if (DL_FocusRadius() > 0.0f && !DL_SurfInFocus(s))
				continue;
			bakeable++;
		}

		if (r_speeds->integer || ((dl_log && dl_log->integer) && now - report_ms > 2000)) {
			DL_RunLog("dl lm: done %i/%i  frame %i  pending %i  reflect=%i  skyportals %i  scale %i  focus=%.0f dbg=%i\n",
				bakeable - pending, bakeable, baked_surfs, pending,
				DL_ReflectEnabled() ? 1 : 0, dl_num_skylights,
				dl_scale ? dl_scale->integer : 0,
				DL_FocusRadius(),
				dl_debug ? dl_debug->integer : 0);
			if (dl_stat_luxels > 0 || dl_stat_sun_rays > 0) {
				DL_RunLog("dl sun: luxels %i lit %i (%.1f%%)  rays %i skyhit %i escape %i\n",
					dl_stat_luxels, dl_stat_luxel_sun,
					dl_stat_luxels > 0 ? (100.0f * dl_stat_luxel_sun / dl_stat_luxels) : 0.0f,
					dl_stat_sun_rays, dl_stat_sun_hit, dl_stat_sun_esc);
			}
			report_ms = now;
		}
	}
}

qboolean R_DynLightPending(void)
{
	int i;

	if (!R_DynLightActive() || !r_worldmodel)
		return false;

	/* First full pass done — never re-hold the loading plaque for
	 * incremental entity-shadow dirties. */
	if (dl_lm_fullpass_done)
		return false;

	/* Only hold loading for nearby incomplete *light* bakes. Reflect-only
	 * incompleteness must not keep the plaque up. */
	for (i = 0; i < r_worldmodel->numsurfaces; i++) {
		msurface_t *surf = r_worldmodel->surfaces + i;
		vec3_t center, delta;
		float area, dist;

		if (!DL_SurfNeedsBake(surf) || surf->dl_baked)
			continue;
		DL_PolyStats(surf, center, &area);
		VectorSubtract(center, r_origin, delta);
		dist = VectorLength(delta);
		if (dist < 2800.0f)
			return true;
	}
	return false;
}

void R_DynLightApplySurface(const msurface_t *surf, float *blocklights, int size)
{
	int i;
	const float *src;

	if (!surf || !blocklights || !surf->dl_light || surf->dl_light_size != size || !surf->dl_baked)
		return;

	src = surf->dl_light;
	for (i = 0; i < size; i++, blocklights += 3, src += 3) {
		blocklights[0] = src[0];
		blocklights[1] = src[1];
		blocklights[2] = src[2];
	}
}

/*
 * Gaussian-bell dlights instead of stock linear (frad - dist).
 * Same MarkLights / dlightbits path as bullets; only the luxel profile changes.
 */
qboolean R_DynLightSoftDlights(const msurface_t *surf, float *blocklights)
{
	int lnum, s, t, smax, tmax, sd, td;
	float fdist, frad, fminlight, fsacc, ftacc, g, peak, tnorm;
	vec3_t impact, local, dlorigin, temp;
	dlight_t *dl;
	mtexinfo_t *tex;
	float *pfBL;
	qboolean rotated = false;

	if (!surf || !blocklights || !surf->plane || !surf->texinfo || !currententity)
		return false;

	smax = (surf->extents[0] >> 4) + 1;
	tmax = (surf->extents[1] >> 4) + 1;
	tex = surf->texinfo;

	if (currententity->angles[0] || currententity->angles[1] || currententity->angles[2])
		rotated = true;

	for (lnum = 0; lnum < r_newrefdef.num_dlights; lnum++) {
		if (!(surf->dlightbits & (1 << lnum)))
			continue;

		dl = &r_newrefdef.dlights[lnum];
		frad = dl->intensity;
		VectorSubtract(dl->origin, currententity->origin, dlorigin);
		if (rotated) {
			VectorCopy(dlorigin, temp);
			dlorigin[0] = DotProduct(temp, currententity->axis[0]);
			dlorigin[1] = DotProduct(temp, currententity->axis[1]);
			dlorigin[2] = DotProduct(temp, currententity->axis[2]);
		}

		if (surf->plane->type < 3)
			fdist = dlorigin[surf->plane->type] - surf->plane->dist;
		else
			fdist = DotProduct(dlorigin, surf->plane->normal) - surf->plane->dist;

		frad -= (float)fabs(fdist);
		if (frad < 1.0f)
			continue;
		fminlight = frad;

		if (surf->plane->type < 3) {
			VectorCopy(dlorigin, impact);
			impact[surf->plane->type] -= fdist;
		} else {
			VectorMA(dlorigin, -fdist, surf->plane->normal, impact);
		}

		local[0] = DotProduct(impact, tex->vecs[0]) + tex->vecs[0][3] - surf->texturemins[0];
		local[1] = DotProduct(impact, tex->vecs[1]) + tex->vecs[1][3] - surf->texturemins[1];

		/* Hot Gaussian core — artificial pools read stronger on walls */
		peak = frad * 1.55f;
		pfBL = blocklights;
		for (t = 0, ftacc = 0; t < tmax; t++, ftacc += 16) {
			td = (int)(local[1] - ftacc);
			if (td < 0)
				td = -td;
			for (s = 0, fsacc = 0; s < smax; s++, fsacc += 16, pfBL += 3) {
				sd = Q_ftol(local[0] - fsacc);
				if (sd < 0)
					sd = -sd;
				if (sd > td)
					fdist = (float)(sd + (td >> 1));
				else
					fdist = (float)(td + (sd >> 1));
				if (fdist >= fminlight)
					continue;
				tnorm = fdist / frad;
				g = expf(-4.5f * tnorm * tnorm);
				pfBL[0] += peak * g * dl->color[0];
				pfBL[1] += peak * g * dl->color[1];
				pfBL[2] += peak * g * dl->color[2];
			}
		}
	}
	return true;
}

static int DL_ThreadCount(int limit)
{
	int threads = dl_threads->integer;
	if (threads <= 0)
		threads = (int)sysconf(_SC_NPROCESSORS_ONLN);
	if (threads < 1) threads = 1;
	if (threads > DL_MAX_THREADS) threads = DL_MAX_THREADS;
	if (limit > 0 && threads > limit) threads = limit;
	return threads;
}

static void DL_RunWorkers(int mode)
{
	pthread_t th[DL_MAX_THREADS];
	dl_job_t jobs[DL_MAX_THREADS];
	int started[DL_MAX_THREADS];
	int i, threads;

	threads = DL_ThreadCount(dl_h);
	for (i = 0; i < threads; i++) {
		jobs[i].y0 = (dl_h * i) / threads;
		jobs[i].y1 = (dl_h * (i + 1)) / threads;
		jobs[i].seed = dl_frame_seed + (unsigned)i * 7919u + 1u;
		jobs[i].mode = mode;
		started[i] = (pthread_create(&th[i], NULL, DL_Worker, &jobs[i]) == 0);
		if (!started[i])
			DL_Worker(&jobs[i]);
	}
	for (i = 0; i < threads; i++) {
		if (started[i])
			pthread_join(th[i], NULL);
	}
}

static void DL_SetupViewRays(void)
{
	int scale, max_w, max_h;
	qboolean path_mode, hybrid;

	scale = dl_scale->integer;
	if (scale < 1) scale = 1;
	if (scale > 8) scale = 8;

	path_mode = R_DynLightPathMode();
	hybrid = (dl_mode && dl_mode->integer == 1);
	/*
	 * Lightmap bake uses high scale as a cheaper budget. Path-trace used the
	 * same cvar and collapsed to 160x128 at "low" — remap so path stays readable.
	 * Hybrid uses a medium overlay res so GI is visible without full replace.
	 */
	if (path_mode) {
		/* Cap for playable framerate on Metal */
		if (scale < 3)
			scale = 3;
		if (scale >= 8)
			scale = 4;
		else if (scale >= 6)
			scale = 3;
		max_w = 480;
		max_h = 270;
	} else if (hybrid) {
		/* Cheap reflection pass resolution */
		if (scale < 4)
			scale = 4;
		max_w = 320;
		max_h = 180;
	} else {
		max_w = 400;
		max_h = 240;
	}

	dl_w = r_newrefdef.width / scale;
	dl_h = r_newrefdef.height / scale;
	if (dl_w < 40) dl_w = 40;
	if (dl_h < 22) dl_h = 22;
	if (dl_w > max_w) dl_w = max_w;
	if (dl_h > max_h) dl_h = max_h;
	dl_tanx = tanf(r_newrefdef.fov_x * M_PI_DIV_360);
	dl_tany = tanf(r_newrefdef.fov_y * M_PI_DIV_360);
	dl_frame_seed += 113;
	DL_EnsureBuffers(dl_w, dl_h);
}

/*
 * Additive second pass: diffuse albedo × baked reflection atlas.
 * Uses the same luxel UVs as lightmaps. Fully skipped when dl_reflect is 0.
 */
void R_DynLightDrawReflect(void)
{
	int i;

	if (!R_DynLightActive() || R_DynLightPathMode())
		return;
	if (!DL_ReflectEnabled() || !r_worldmodel || !gl_state.reflectmap_textures)
		return;
	if (!qglMTexCoord2fSGIS)
		return;

	qglDepthMask(GL_FALSE);
	qglDepthFunc(GL_EQUAL);
	qglEnable(GL_BLEND);
	qglBlendFunc(GL_SRC_ALPHA, GL_ONE);
	qglDisable(GL_ALPHA_TEST);

	GL_EnableMultitexture(true);
	GL_SelectTexture(0);
	GL_TexEnv(GL_MODULATE);
	GL_SelectTexture(1);
	GL_TexEnv(GL_MODULATE);
	qglColor4f(1.0f, 1.0f, 1.0f, 1.0f);

	for (i = 0; i < r_worldmodel->numsurfaces; i++) {
		msurface_t *surf = r_worldmodel->surfaces + i;
		image_t *image;
		glpoly_t *p;
		float *v;
		int n, j;

		if (surf->visframe != r_framecount)
			continue;
		if (!surf->dl_reflect_baked || !surf->dl_reflect || !surf->polys)
			continue;
		if (!DL_SurfNeedsBake(surf))
			continue;

		image = surf->texinfo->image;
		if (!image)
			continue;

		GL_MBind(0, image->texnum);
		GL_MBind(1, gl_state.reflectmap_textures + surf->lightmaptexturenum);

		p = surf->polys;
		n = p->numverts;
		v = p->verts[0];
		qglBegin(GL_POLYGON);
		for (j = 0; j < n; j++, v += VERTEXSIZE) {
			qglMTexCoord2fSGIS(QGL_TEXTURE0, v[3], v[4]);
			qglMTexCoord2fSGIS(QGL_TEXTURE1, v[5], v[6]);
			qglVertex3fv(v);
		}
		qglEnd();
	}

	GL_SelectTexture(0);
	GL_EnableMultitexture(false);
	qglBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
	qglDisable(GL_BLEND);
	qglDepthFunc(GL_LEQUAL);
	qglDepthMask(GL_TRUE);
	qglColor4fv(colorWhite);
}

void R_DynLightPostFrame(void)
{
	/* Replaces the old noisy screen-space glossy overlay */
	R_DynLightDrawReflect();
}

#if 0

static qboolean DL_PathTraceFrame(void)
{
	int t0, t1;
	float blend, moved, rot;
	qboolean used_gpu = false;

	DL_SetupViewRays();

	dl_stat_hit = dl_stat_sky = dl_stat_miss = 0;
	t0 = Sys_Milliseconds();
#ifdef __APPLE__
	if (dl_gpu && dl_gpu->integer && DL_GPU_Active() && dl_frame_buf) {
		int spp = dl_spp ? dl_spp->integer : 1;
		int pixels = dl_w * dl_h;
		/* Prefer speed; temporal accum cleans noise while standing still */
		if (pixels > 80000 && spp > 1)
			spp = 1;
		else if (spp > 2)
			spp = 2;
		if (spp < 1) spp = 1;
		used_gpu = DL_GPU_PathTrace(dl_w, dl_h, dl_tanx, dl_tany,
			r_origin, viewAxis[0], viewAxis[1], viewAxis[2],
			dl_skylight ? dl_skylight->value : 2.4f,
			dl_lightscale ? dl_lightscale->value : 1.35f,
			dl_bounces ? dl_bounces->integer : 0,
			spp,
			dl_frame_seed,
			dl_frame_buf, dl_zeye);
	}
#endif
	if (!used_gpu)
		DL_RunWorkers(0);
	t1 = Sys_Milliseconds();

	blend = 1.0f;
	if (dl_accum->integer && !dl_first_frame) {
		vec3_t delta;
		VectorSubtract(r_origin, dl_prev_org, delta);
		moved = VectorLength(delta);
		rot = 1.0f - DotProduct(viewAxis[0], dl_prev_fwd);
		if (moved > 8.0f || rot > 0.02f)
			blend = 1.0f;
		else if (moved > 1.0f || rot > 0.002f)
			blend = 0.28f;
		else
			blend = 0.04f; /* settle faster while standing still */
	}
	dl_first_frame = 0;
	VectorCopy(r_origin, dl_prev_org);
	VectorCopy(viewAxis[0], dl_prev_fwd);

	DL_TonemapBlit(blend);
	DL_DrawQuad();
	DL_WriteDepth();
	DL_DrawEntities();

	if (dl_dump->integer) {
		static int dump_frames;
		dump_frames++;
		if (dump_frames == 6) {
			DL_DumpTGA();
			if (dl_dump->integer >= 2)
				Cbuf_AddText("quit\n");
		}
	}

	{
		static int report_ms;
		int now = Sys_Milliseconds();
		if (r_speeds->integer || ((dl_log && dl_log->integer) && now - report_ms > 2000)) {
			DL_RunLog("rt path: %s  %ix%i  %i ms  spp %i  lights %i  ents %i  bounce %i  scale %i\n",
				used_gpu ? "GPU" : "CPU",
				dl_w, dl_h, t1 - t0,
				dl_spp ? dl_spp->integer : 1,
				dl_num_lights, dl_num_ents,
				dl_bounces ? dl_bounces->integer : 0,
				dl_scale ? dl_scale->integer : 0);
			report_ms = now;
		}
	}

	return true;
}
#endif

static void DL_ForceStockLightmaps(void)
{
	int i;

	if (!r_worldmodel)
		return;
	for (i = 0; i < r_worldmodel->numsurfaces; i++) {
		msurface_t *s = r_worldmodel->surfaces + i;
		if (!s->samples)
			continue;
		s->dl_baked = 0;
		s->dl_dirty = 1; /* force one rebuild from BSP samples */
		s->dl_reflect_baked = 0;
		s->dl_reflect_dirty = 0;
		s->cached_light[0] = -999.0f;
	}
	dl_lm_algo = 0;
	dl_lm_fullpass_done = 0;
}

static void DL_PushEmitDlights(void);

qboolean R_DynLightFrame(void)
{
	static qboolean warned;
	static qboolean was_active;

	if (!R_DynLightEnabled()) {
		if (was_active) {
			DL_ForceStockLightmaps();
			Com_Printf("dynlight: restored stock lightmaps\n");
			was_active = false;
		}
		return false;
	}
	was_active = true;

	if (!warned) {
		DL_RunLog("dynlight: active  gpu=%s  scale=%i  skylight=%.2f  lightscale=%.2f  reflect=%.2f\n",
#ifdef __APPLE__
			(dl_gpu && dl_gpu->integer && DL_GPU_Active()) ? "Metal" : "off",
#else
			"off",
#endif
			dl_scale ? dl_scale->integer : 0,
			dl_skylight ? dl_skylight->value : 0.0f,
			dl_lightscale ? dl_lightscale->value : 0.0f,
			dl_reflect ? dl_reflect->value : 0.0f);
		warned = true;
	}

	if (dl_light_world != r_worldmodel) {
		DL_FreeSurfaceCaches();
		DL_CollectLights();
		dl_lm_cursor = 0;
		dl_lm_surf_cursor = 0;
		dl_lm_algo = 0;
		dl_lm_fullpass_done = 0;
		DL_ResetReflectAtlasPages();
#ifdef __APPLE__
		DL_GPU_InvalidateWorld();
#endif
	}

	if (dl_entity_shadows && dl_entity_shadows->integer)
		DL_CollectEntities();
	else
		dl_num_ents = 0;

	/* After R_PushDlights, before R_DrawWorld — fixture pools on crushed bake */
	DL_PushEmitDlights();

	/* World entity at origin 0 — SoftDlights subtracts currententity->origin */
	{
		static entity_t dl_worldent;
		memset(&dl_worldent, 0, sizeof(dl_worldent));
		currententity = &dl_worldent;
	}

	DL_UpdateLightmaps();
	return false;
}


/*
 * Same counting as bullet lights (V_AddLight → MarkLights → AddDynamicLights):
 *   intensity = radius in world units (blaster uses ~200)
 *   color     = RGB in 0..1
 * Soft pools come from stock (intensity - dist) * color on luxels.
 */
static void DL_PushOneDlight(const vec3_t origin, float intensity,
	float r, float g, float b)
{
	dlight_t *dl;
	int bit;

	if (!r_worldmodel || r_newrefdef.num_dlights >= MAX_DLIGHTS)
		return;
	if (intensity < 1.0f)
		return;
	dl = &r_newrefdef.dlights[r_newrefdef.num_dlights];
	bit = 1 << r_newrefdef.num_dlights;
	VectorCopy(origin, dl->origin);
	dl->intensity = intensity;
	dl->color[0] = r;
	dl->color[1] = g;
	dl->color[2] = b;
	r_newrefdef.num_dlights++;
	R_MarkLights(dl, bit, r_worldmodel->nodes);
}

static void DL_PushEmitDlights(void)
{
	int i, j, added = 0;
	int best[20];
	float best_score[20];
	int nbest = 0;
	vec3_t sunDir, sunOrg;
	/* Same red/orange for every artificial fixture */
	const float fix_r = 1.00f, fix_g = 0.38f, fix_b = 0.10f;

	if (!r_worldmodel)
		return;

	for (i = 0; i < 20; i++) {
		best[i] = -1;
		best_score[i] = 1e12f;
	}

	/*
	 * Prefer fixtures on player-visible walls (in front of view), not only
	 * the nearest lamps behind you — otherwise distant visible walls stay
	 * dark until you walk up to them.
	 */
	for (i = 0; i < dl_num_lights; i++) {
		const dl_light_t *L = &dl_lights[i];
		vec3_t d;
		float dist, facing, score;
		int placed = 0;
		VectorSubtract(L->center, r_origin, d);
		dist = VectorLength(d);
		/* How far from the player a fixture may be selected / switched on */
		if (dist < 1.0f || dist > 38400.0f)
			continue;
		VectorScale(d, 1.0f / dist, d);
		facing = DotProduct(d, viewAxis[0]);
		/* Skip lamps clearly behind the view unless very close */
		if (facing < -0.05f && dist > 350.0f)
			continue;
		/* Lower score = better: favor forward + nearer */
		score = dist / (0.40f + (facing > 0.0f ? facing : 0.0f));
		for (j = 0; j < nbest; j++) {
			if (score < best_score[j]) {
				int m;
				if (nbest < 16)
					nbest++;
				for (m = nbest - 1; m > j; m--) {
					best[m] = best[m - 1];
					best_score[m] = best_score[m - 1];
				}
				best[j] = i;
				best_score[j] = score;
				placed = 1;
				break;
			}
		}
		if (!placed && nbest < 16) {
			best[nbest] = i;
			best_score[nbest] = score;
			nbest++;
		}
	}

	for (i = 0; i < nbest; i++) {
		DL_PushOneDlight(dl_lights[best[i]].center, 240.0f, fix_r, fix_g, fix_b);
		added++;
	}

	/* Sun disabled for now — will be reimplemented differently. */

	if (added && r_speeds && r_speeds->integer)
		Com_Printf("dl emit dlights %i (fixtures only, no sun)\n", added);
	(void)sunDir;
	(void)sunOrg;
}

void R_DynLightPoint(const vec3_t p, vec3_t color)
{
	int lnum;
	dlight_t *dl;
	float add, mod;

	/*
	 * Spherical fallback (weapons / no floor hit). Prefer R_DynLightPointOnSurf
	 * for world props so lighting matches the luxel under them.
	 */
	if (!R_DynLightActive())
		return;
	if (!r_worldmodel || dl_light_world != r_worldmodel)
		return;
	if (currententity) {
		if ((currententity->flags & RF_WEAPONMODEL) &&
			(!dl_weapon_light || !dl_weapon_light->integer))
			return;
		if (!(currententity->flags & RF_WEAPONMODEL) &&
			(!dl_entity_light || !dl_entity_light->integer))
			return;
	} else if (!dl_entity_light || !dl_entity_light->integer) {
		return;
	}

	VectorClear(color);
	dl = r_newrefdef.dlights;
	for (lnum = 0; lnum < r_newrefdef.num_dlights; lnum++, dl++) {
		add = dl->intensity - (float)Distance(p, dl->origin);
		if (add <= 0.0f)
			continue;
		{
			float t = 1.0f - add / dl->intensity;
			float g = expf(-4.5f * t * t);
			add = dl->intensity * 1.55f * g * ONEDIV256;
		}
		VectorMA(color, add, dl->color, color);
	}
	mod = gl_modulate ? gl_modulate->value : 1.0f;
	VectorScale(color, mod, color);
}

/*
 * Same Gaussian SoftDlights contribution the floor luxel gets — so a barrel
 * on a black floor goes black instead of staying lit by spherical wall fixtures.
 */
void R_DynLightPointOnSurf(const msurface_t *surf, int ds, int dt, vec3_t color)
{
	int lnum, smax, tmax, luxel, sd, td;
	float fdist, frad, fminlight, g, peak, tnorm, mod, fs, ft;
	vec3_t impact, local, dlorigin;
	dlight_t *dl;
	mtexinfo_t *tex;
	const float *base;

	if (!R_DynLightActive())
		return;
	if (!r_worldmodel || dl_light_world != r_worldmodel)
		return;
	if (!surf || !surf->plane || !surf->texinfo)
		return;
	/* Weapon and world props share this path */
	if (currententity && (currententity->flags & RF_WEAPONMODEL)) {
		if (!dl_weapon_light || !dl_weapon_light->integer)
			return;
	} else if (!dl_entity_light || !dl_entity_light->integer) {
		return;
	}

	VectorClear(color);

	smax = (surf->extents[0] >> 4) + 1;
	tmax = (surf->extents[1] >> 4) + 1;
	luxel = (dt >> 4) * smax + (ds >> 4);
	if (luxel < 0 || luxel >= smax * tmax)
		return;

	/* Black bake base (usually zero) — same units SoftDlights writes into blocklights */
	if (surf->dl_baked && surf->dl_light && surf->dl_light_size == smax * tmax) {
		base = surf->dl_light + luxel * 3;
		color[0] = base[0] * ONEDIV255;
		color[1] = base[1] * ONEDIV255;
		color[2] = base[2] * ONEDIV255;
	}

	/*
	 * Match the marks BuildLightMap/SoftDlights use: stock marks with
	 * r_framecount+1, so the live frame sees last frame's bits (== r_framecount).
	 */
	if (surf->dlightframe == r_framecount) {
		tex = surf->texinfo;
		fs = (float)((ds >> 4) << 4);
		ft = (float)((dt >> 4) << 4);

		for (lnum = 0; lnum < r_newrefdef.num_dlights; lnum++) {
			if (!(surf->dlightbits & (1 << lnum)))
				continue;

			dl = &r_newrefdef.dlights[lnum];
			frad = dl->intensity;
			/* World surface — light in world space (not entity-local) */
			VectorCopy(dl->origin, dlorigin);

			if (surf->plane->type < 3)
				fdist = dlorigin[surf->plane->type] - surf->plane->dist;
			else
				fdist = DotProduct(dlorigin, surf->plane->normal) - surf->plane->dist;

			frad -= (float)fabs(fdist);
			if (frad < 1.0f)
				continue;
			fminlight = frad;

			if (surf->plane->type < 3) {
				VectorCopy(dlorigin, impact);
				impact[surf->plane->type] -= fdist;
			} else {
				VectorMA(dlorigin, -fdist, surf->plane->normal, impact);
			}

			local[0] = DotProduct(impact, tex->vecs[0]) + tex->vecs[0][3] - surf->texturemins[0];
			local[1] = DotProduct(impact, tex->vecs[1]) + tex->vecs[1][3] - surf->texturemins[1];

			sd = Q_ftol(local[0] - fs);
			if (sd < 0)
				sd = -sd;
			td = Q_ftol(local[1] - ft);
			if (td < 0)
				td = -td;
			if (sd > td)
				fdist = (float)(sd + (td >> 1));
			else
				fdist = (float)(td + (sd >> 1));
			if (fdist >= fminlight)
				continue;

			tnorm = fdist / frad;
			g = expf(-4.5f * tnorm * tnorm);
			peak = frad * 1.55f * g * ONEDIV255;
			color[0] += peak * dl->color[0];
			color[1] += peak * dl->color[1];
			color[2] += peak * dl->color[2];
		}
	}

	mod = gl_modulate ? gl_modulate->value : 1.0f;
	VectorScale(color, mod, color);
}

void R_DynLightInit(void)
{
	dl_enable = Cvar_Get("dl_enable", "1", CVAR_ARCHIVE);
	dl_scale = Cvar_Get("dl_scale", "4", CVAR_ARCHIVE);
	dl_mode = Cvar_Get("dl_mode", "0", CVAR_ARCHIVE); /* lightmaps = middle path */
	dl_bounces = Cvar_Get("dl_bounces", "0", CVAR_ARCHIVE);
	dl_accum = Cvar_Get("dl_accum", "1", CVAR_ARCHIVE);
	dl_exposure = Cvar_Get("dl_exposure", "2.6", CVAR_ARCHIVE);
	dl_lightscale = Cvar_Get("dl_lightscale", "1.35", CVAR_ARCHIVE);
	dl_skylight = Cvar_Get("dl_skylight", "2.4", CVAR_ARCHIVE);
	dl_reflect = Cvar_Get("dl_reflect", "0", CVAR_ARCHIVE);
	dl_threads = Cvar_Get("dl_threads", "0", CVAR_ARCHIVE);
	dl_weapon_light = Cvar_Get("dl_weapon_light", "1", CVAR_ARCHIVE);
	dl_entity_light = Cvar_Get("dl_entity_light", "1", CVAR_ARCHIVE);
	dl_entity_shadows = Cvar_Get("dl_entity_shadows", "1", CVAR_ARCHIVE);
	dl_dump = Cvar_Get("dl_dump", "0", 0);
	dl_focus = Cvar_Get("dl_focus", "0", CVAR_ARCHIVE);
	dl_debug = Cvar_Get("dl_debug", "0", 0);
#ifdef __APPLE__
	dl_gpu = Cvar_Get("dl_gpu", "1", CVAR_ARCHIVE);
#else
	dl_gpu = Cvar_Get("dl_gpu", "0", CVAR_ARCHIVE);
#endif
	dl_spp = Cvar_Get("dl_spp", "1", CVAR_ARCHIVE);
	dl_log = Cvar_Get("dl_log", "1", CVAR_ARCHIVE);
	dl_tex_ready = false;
	dl_texnum = 0;
	dl_refl_tex_ready = false;
	dl_refl_texnum = 0;
	dl_first_frame = 1;
	dl_lm_cursor = 0;
	dl_lm_surf_cursor = 0;
	dl_lm_fullpass_done = 0;
	dl_runlog_frame = 0;
#ifdef __APPLE__
	if (dl_gpu->integer) {
		if (DL_GPU_Init())
			DL_RunLog("dynlight: Metal GPU init OK\n");
		else
			DL_RunLog("dynlight: Metal GPU init FAILED — using CPU\n");
	} else {
		DL_RunLog("dynlight: dl_gpu 0 — CPU tracer\n");
	}
#else
	DL_RunLog("dynlight: CPU tracer (non-Apple build)\n");
#endif
}

void R_DynLightShutdown(void)
{
	if (dl_runlog) {
		fprintf(dl_runlog, "======== DL session end ========\n");
		fclose(dl_runlog);
		dl_runlog = NULL;
	}
#ifdef __APPLE__
	DL_GPU_Shutdown();
#endif
	DL_FreeSurfaceCaches();
	if (dl_pixels) {
		Z_Free(dl_pixels);
		dl_pixels = NULL;
	}
	if (dl_accum_buf) {
		Z_Free(dl_accum_buf);
		dl_accum_buf = NULL;
	}
	if (dl_frame_buf) {
		Z_Free(dl_frame_buf);
		dl_frame_buf = NULL;
	}
	if (dl_zeye) {
		Z_Free(dl_zeye);
		dl_zeye = NULL;
	}
	if (dl_refl_pixels) {
		Z_Free(dl_refl_pixels);
		dl_refl_pixels = NULL;
	}
	dl_buf_size = 0;
	if (dl_tex_ready) {
		qglDeleteTextures(1, &dl_texnum);
		dl_tex_ready = false;
	}
	if (dl_refl_tex_ready) {
		qglDeleteTextures(1, &dl_refl_texnum);
		dl_refl_tex_ready = false;
	}
	dl_num_lights = 0;
	dl_num_skylights = 0;
	dl_num_ents = 0;
	dl_light_world = NULL;
}
