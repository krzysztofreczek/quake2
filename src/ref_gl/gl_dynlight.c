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
 *   dl_sun_yaw 0       sun azimuth degrees (0=+X, 90=+Y)
 *   dl_sun_pitch 90    sun elevation (90=overhead, 0=horizon)
 *   dl_reflect 0.25    0 disables reflections
 *   Commands: dl_sun_left/right/higher/lower/top
 */
#include "gl_local.h"

extern int r_dlightframecount;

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
	qboolean	is_local;	/* FP player capsule — floor/overhead shadows only */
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
static cvar_t	*dl_sun_yaw;	/* degrees: 0=+X, 90=+Y */
static cvar_t	*dl_sun_pitch;	/* degrees: 90=zenith, 0=horizon */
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

/* Instant-radiosity style VPLs: portal/sun rays → SoftDlight pools */
#define DL_MAX_VPLS			64
#define DL_VPL_PUSH_MAX		24	/* leave room for fixture SoftDlights */
#define DL_VPL_PRIMARY_RAYS	128	/* more hit VPLs for RT-like surface pools */
#define DL_VPL_BOUNCE_RAYS	4	/* secondary rays per primary hit */
typedef struct {
	vec3_t	origin;
	float	energy;
	float	r, g, b;
} dl_vpl_t;
static dl_vpl_t		dl_vpls[DL_MAX_VPLS];
static int			dl_num_vpls;
static float		dl_vpl_yaw = -9999.0f;
static float		dl_vpl_pitch = -9999.0f;
static const bspModel_t	*dl_vpl_world;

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
	float yaw, pitch, cy, sy, cp, sp;

	/* Controllable directional sun — default overhead (pitch 90). */
	yaw = dl_sun_yaw ? dl_sun_yaw->value : 0.0f;
	pitch = dl_sun_pitch ? dl_sun_pitch->value : 90.0f;
	if (pitch < 5.0f)
		pitch = 5.0f;
	if (pitch > 89.9f)
		pitch = 89.9f;
	yaw = DEG2RAD(yaw);
	pitch = DEG2RAD(pitch);
	cy = cosf(yaw);
	sy = sinf(yaw);
	cp = cosf(pitch);
	sp = sinf(pitch);
	dir[0] = cp * cy;
	dir[1] = cp * sy;
	dir[2] = sp;
	VectorNormalize(dir);
}

static void DL_SunSetAngles(float yaw, float pitch)
{
	char buf[32];

	if (pitch < 5.0f)
		pitch = 5.0f;
	if (pitch > 89.9f)
		pitch = 89.9f;
	while (yaw > 180.0f)
		yaw -= 360.0f;
	while (yaw < -180.0f)
		yaw += 360.0f;
	Com_sprintf(buf, sizeof(buf), "%.1f", yaw);
	Cvar_Set("dl_sun_yaw", buf);
	Com_sprintf(buf, sizeof(buf), "%.1f", pitch);
	Cvar_Set("dl_sun_pitch", buf);
	Com_Printf("dl sun: yaw %.0f  pitch %.0f (rebaking)\n", yaw, pitch);
}

static void DL_SunLeft_f(void)
{
	float yaw = dl_sun_yaw ? dl_sun_yaw->value : 0.0f;
	float pitch = dl_sun_pitch ? dl_sun_pitch->value : 90.0f;
	DL_SunSetAngles(yaw - 15.0f, pitch);
}

static void DL_SunRight_f(void)
{
	float yaw = dl_sun_yaw ? dl_sun_yaw->value : 0.0f;
	float pitch = dl_sun_pitch ? dl_sun_pitch->value : 90.0f;
	DL_SunSetAngles(yaw + 15.0f, pitch);
}

static void DL_SunHigher_f(void)
{
	float yaw = dl_sun_yaw ? dl_sun_yaw->value : 0.0f;
	float pitch = dl_sun_pitch ? dl_sun_pitch->value : 90.0f;
	DL_SunSetAngles(yaw, pitch + 5.0f);
}

static void DL_SunLower_f(void)
{
	float yaw = dl_sun_yaw ? dl_sun_yaw->value : 0.0f;
	float pitch = dl_sun_pitch ? dl_sun_pitch->value : 90.0f;
	DL_SunSetAngles(yaw, pitch - 5.0f);
}

static void DL_SunTop_f(void)
{
	DL_SunSetAngles(0.0f, 89.9f);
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

		/*
		 * Skip FP viewer model (always in the list for mirrors) — it sits in
		 * SoftDlight luxel→bulb segments and darkens walls as you turn.
		 * Beams / ghosts skip. Path-mode CPU fallback keeps the view weapon
		 * as an AABB so the gun is not missing when Metal is off.
		 */
		if (ent->flags & (RF_BEAM | RF_VIEWERMODEL | RF_TRANSLUCENT))
			continue;
		/* Path mode keeps the view weapon as an AABB for CPU fallback. */
		if ((ent->flags & RF_WEAPONMODEL) &&
			!(dl_mode && dl_mode->integer >= 2))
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
			/* Half-diagonal; skip tiny bobbing pickups (weird angle blotches). */
			e->radius = 0.5f * VectorLength(ext);
		}
		/* Keep items (~armor/ammo) as casters; skip dust-sized pickups. */
		if (e->radius < 10.0f)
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
		e->is_local = false;
		e->valid = true;
		dl_num_ents++;
	}

	/*
	 * Local player capsule for floor / overhead SoftDlights shadows only.
	 * A full vieworg OBB on every luxel→bulb segment carved view-dependent
	 * wall wedges as you turned — is_local shadows skip vertical walls.
	 */
	if (dl_num_ents < DL_MAX_ENTS) {
		dl_ent_t *e = &dl_ents[dl_num_ents];
		memset(e, 0, sizeof(*e));
		e->origin[0] = r_origin[0];
		e->origin[1] = r_origin[1];
		e->origin[2] = r_origin[2] - 22.0f;
		e->axis[0][0] = e->axis[1][1] = e->axis[2][2] = 1.0f;
		e->mins[0] = -16.0f; e->mins[1] = -16.0f; e->mins[2] = -24.0f;
		e->maxs[0] = 16.0f; e->maxs[1] = 16.0f; e->maxs[2] = 32.0f;
		e->radius = 28.0f;
		e->is_local = true;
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
			vec3_t sn;
			qboolean overhead;
			if (dl_num_skylights >= DL_MAX_LIGHTS)
				continue;
			DL_PolyStats(s, center, &area);
			if (area < 8.0f)
				continue;
			DL_SurfNormal(s, sn);
			/* Ceiling / floor holes face mostly vertical — keep larger ones. */
			overhead = (fabsf(sn[2]) > 0.55f);
			half0 = s->extents[0] * 0.5f;
			half1 = s->extents[1] * 0.5f;
			/* Drop giant outdoor sky shells; allow bigger roof shafts. */
			if (overhead) {
				if (half0 > 420.0f || half1 > 420.0f || area > 120000.0f)
					continue;
			} else {
				if (half0 > 160.0f || half1 > 160.0f || area > 48000.0f)
					continue;
			}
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
	/*
	 * Default GL_UNPACK_ALIGNMENT is 4. RGB rows whose byte length is not a
	 * multiple of 4 (ultra widths like 426 or 675) are read skewed — the
	 * blit looks tilted and channel-scrambled. Pad each row out to 4 bytes.
	 */
	{
		int row = dl_w * 3;
		int stride = (row + 3) & ~3;
		const byte *upload = dl_pixels;
		byte *padded = NULL;

		if (stride != row) {
			int y;
			padded = (byte *)malloc((size_t)stride * (size_t)dl_h);
			if (!padded)
				return;
			for (y = 0; y < dl_h; y++) {
				memcpy(padded + y * stride, dl_pixels + y * row, (size_t)row);
				if (stride > row)
					memset(padded + y * stride + row, 0, (size_t)(stride - row));
			}
			upload = padded;
		}
		qglTexImage2D(GL_TEXTURE_2D, 0, GL_RGB, dl_w, dl_h, 0, GL_RGB, GL_UNSIGNED_BYTE, upload);
		free(padded);
	}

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
	return R_DynLightEnabled() && dl_mode && dl_mode->integer >= 2;
}

static void DL_FreeSurfaceCaches(void)
{
	int i;

	dl_num_vpls = 0;
	dl_vpl_world = NULL;
	dl_vpl_yaw = -9999.0f;
	dl_vpl_pitch = -9999.0f;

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

static void DL_LuxelOriginF(const msurface_t *surf, float s, float t, vec3_t out)
{
	mtexinfo_t *tex = surf->texinfo;
	vec3_t facemid, normal;
	float area, starts, startt, mids, midt, ds, dt, len0, len1, dist;
	int i;

	DL_PolyStats(surf, facemid, &area);
	starts = (float)surf->texturemins[0] + s * 16.0f + 8.0f;
	startt = (float)surf->texturemins[1] + t * 16.0f + 8.0f;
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

static void DL_LuxelOrigin(const msurface_t *surf, int s, int t, vec3_t out)
{
	DL_LuxelOriginF(surf, (float)s, (float)t, out);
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
	 * Bake stays black (algo 104) — entity shadows are SoftDlights occlusion
	 * at draw time, not progressive luxel bake.
	 */
	(void)luxelPos;
	(void)normal;
	(void)dl_entity_shadows;
	return 1.0f;
}

/*
 * Index of the first model OBB between `from` and `to`, or -1.
 * SoftDlights / sun-shadow passes use this so player/enemies/items carve
 * dynamic shadows. Local player is filtered by the caller (floors only).
 */
static int DL_EntityBlockerIndex(const vec3_t from, const vec3_t to)
{
	vec3_t d;
	float dist;
	int i;

	if (dl_num_ents < 1)
		return -1;
	VectorSubtract(to, from, d);
	dist = VectorLength(d);
	if (dist < 4.0f)
		return -1;
	VectorScale(d, 1.0f / dist, d);
	for (i = 0; i < dl_num_ents; i++) {
		const dl_ent_t *e = &dl_ents[i];
		float t;
		vec3_t pos, n, toE;
		float along, perp2, r, near2;
		if (!e->valid)
			continue;
		/* Luxel sitting inside / on the caster — don't self-shadow the wall. */
		VectorSubtract(e->origin, from, toE);
		near2 = DotProduct(toE, toE);
		r = e->radius + 8.0f;
		if (near2 < r * r)
			continue;
		along = DotProduct(toE, d);
		if (along < 0.0f || along > dist)
			continue;
		perp2 = near2 - along * along;
		if (perp2 > r * r)
			continue;
		if (!DL_RayOrientedAABB(from, d, DL_EPS, dist - 2.0f, e, &t, pos, n))
			continue;
		return i;
	}
	return -1;
}

static qboolean DL_EntityBlocksSegment(const vec3_t from, const vec3_t to)
{
	return DL_EntityBlockerIndex(from, to) >= 0;
}

/* Local FP capsule only shadows floors / near-overhead SoftDlights. */
static qboolean DL_LocalShadowApplies(const dl_ent_t *e, const msurface_t *surf,
	const vec3_t light_world)
{
	float up;

	if (!e || !e->is_local || !surf || !surf->plane)
		return true;
	up = surf->plane->normal[2];
	if (surf->flags & SURF_PLANEBACK)
		up = -up;
	if (up >= 0.40f)
		return true; /* floors / ramps */
	/* Overhead SoftDlight onto a wall still gets a soft contact shadow. */
	if (light_world[2] > e->origin[2] + 48.0f)
		return true;
	return false;
}

/*
 * Snap sample points onto a shared world lattice so adjacent brush faces
 * (different lightmap tiles) evaluate SoftSunVis / bounce at the same spots —
 * cuts the blocky "texture tail" seams without cross-surface heal zippers.
 */
static void DL_SnapWorldGrid(vec3_t p, float grid)
{
	if (grid < 1.0f)
		grid = 1.0f;
	p[0] = floorf(p[0] / grid + 0.5f) * grid;
	p[1] = floorf(p[1] / grid + 0.5f) * grid;
	p[2] = floorf(p[2] / grid + 0.5f) * grid;
}

/*
 * Soft sun visibility 0..1 — denser disk (algo 97).
 */
static float DL_SoftSunVis(const vec3_t luxelPos, const vec3_t normal)
{
	vec3_t origin, sun, d;
	dl_hit_t hit;
	float nd, sum = 0.0f, wsum = 0.0f, w;
	int i;
	/* ~1.2° disk — 9 samples for smoother penumbra */
	static const float jx[] = {
		0.00f, 0.014f, -0.014f, 0.00f, 0.00f, 0.012f, -0.012f, 0.012f, -0.012f
	};
	static const float jy[] = {
		0.00f, 0.00f, 0.00f, 0.014f, -0.014f, 0.012f, 0.012f, -0.012f, -0.012f
	};

	VectorMA(luxelPos, DL_EPS * 3.0f, normal, origin);
	DL_SunDir(sun);
	for (i = 0; i < 9; i++) {
		d[0] = sun[0] + jx[i];
		d[1] = sun[1] + jy[i];
		d[2] = sun[2];
		VectorNormalize(d);
		nd = DotProduct(normal, d);
		if (nd <= 0.02f)
			continue;
		w = (i == 0) ? 4.0f : 1.0f;
		wsum += w;
		__sync_fetch_and_add(&dl_stat_sun_rays, 1);
		/*
		 * Only true sky hits, or upward escapes (roof holes). Sideways BSP
		 * misses used to light wrong indoor walls through thin leaks.
		 */
		if (!DL_Trace(origin, d, DL_EPS, DL_MAX_DIST, &hit)) {
			if (d[2] > 0.35f) {
				__sync_fetch_and_add(&dl_stat_sun_esc, 1);
				sum += w;
			}
		} else if (hit.sky) {
			__sync_fetch_and_add(&dl_stat_sun_hit, 1);
			sum += w;
		}
	}
	if (wsum < 1e-4f)
		return 0.0f;
	return sum / wsum;
}

/*
 * World-space footprint — denser 9-tap lattice (algo 97). Center snapped so
 * abutting lightmap tiles share sample points.
 */
static float DL_SoftSunVisWorld(const vec3_t luxelPos, const vec3_t normal, float step)
{
	vec3_t base, pos;
	float sum = 0.0f;
	int i;
	/* center + cardinals + diagonals */
	static const float ox[] = { 0, 1, -1, 0, 0, 0.7f, -0.7f, 0.7f, -0.7f };
	static const float oy[] = { 0, 0, 0, 1, -1, 0.7f, 0.7f, -0.7f, -0.7f };
	static const float oz[] = { 0, 0, 0, 0, 0, 0, 0, 0, 0 };

	VectorCopy(luxelPos, base);
	DL_SnapWorldGrid(base, step);
	for (i = 0; i < 9; i++) {
		pos[0] = base[0] + ox[i] * step;
		pos[1] = base[1] + oy[i] * step;
		pos[2] = base[2] + oz[i] * step;
		sum += DL_SoftSunVis(pos, normal);
	}
	return sum * (1.0f / 9.0f);
}

/* Compat wrapper — shade uses DL_SoftSunVisWorld directly now */
static float DL_SoftSunVisFootprint(msurface_t *surf, const vec3_t luxelPos, const vec3_t normal)
{
	(void)surf;
	return DL_SoftSunVisWorld(luxelPos, normal, 4.0f);
}

/*
 * First bounce — denser hemisphere (algo 97). Wakes dark walls next to
 * sunlit floors/walls without washing sealed rooms.
 */
static float DL_IndirectSun(const vec3_t luxelPos, const vec3_t normal)
{
	vec3_t origin, dir, sun, to_sun;
	dl_hit_t hit;
	float sum = 0.0f, wsum = 0.0f, nd, ind, sv;
	int i;
	static const float ox[] = {
		0.55f, -0.55f, 0.00f, 0.00f, 0.40f, -0.40f,
		0.70f, -0.70f, 0.25f, -0.25f, 0.50f, -0.50f
	};
	static const float oy[] = {
		0.00f, 0.00f, 0.55f, -0.55f, 0.40f, 0.40f,
		0.25f, -0.25f, 0.70f, -0.70f, -0.50f, 0.50f
	};
	static const float oz[] = {
		0.70f, 0.70f, 0.70f, 0.70f, 0.55f, 0.55f,
		0.45f, 0.45f, 0.45f, 0.45f, 0.60f, 0.60f
	};

	VectorMA(luxelPos, DL_EPS * 4.0f, normal, origin);
	/* Same lattice as SoftSunVisWorld — bounce blotches lined up across tiles */
	DL_SnapWorldGrid(origin, 4.0f);
	DL_SunDir(sun);
	for (i = 0; i < 12; i++) {
		dir[0] = normal[0] * 0.85f + ox[i];
		dir[1] = normal[1] * 0.85f + oy[i];
		dir[2] = normal[2] * 0.85f + oz[i];
		VectorNormalize(dir);
		nd = DotProduct(normal, dir);
		if (nd <= 0.08f)
			continue;
		wsum += nd;
		__sync_fetch_and_add(&dl_stat_sun_rays, 1);
		if (!DL_Trace(origin, dir, DL_EPS, 640.0f, &hit)) {
			if (dir[2] > 0.45f)
				sum += nd * 0.12f; /* weak open-sky bounce */
			continue;
		}
		if (hit.sky) {
			sum += nd * 0.22f;
			continue;
		}
		if (!hit.surf || !hit.surf->plane)
			continue;
		ind = -DotProduct(hit.normal, dir);
		if (ind < 0.05f)
			continue;
		/* Single sun ray at the hit — much cheaper than SoftSunVisWorld */
		VectorMA(hit.pos, DL_EPS * 3.0f, hit.normal, to_sun);
		VectorCopy(sun, dir);
		__sync_fetch_and_add(&dl_stat_sun_rays, 1);
		sv = 0.0f;
		if (!DL_Trace(to_sun, dir, DL_EPS, DL_MAX_DIST, &hit)) {
			if (dir[2] > 0.35f)
				sv = 1.0f;
		} else if (hit.sky) {
			sv = 1.0f;
		}
		sum += nd * ind * sv * 0.65f;
	}
	if (wsum < 1e-4f)
		return 0.0f;
	sv = sum / wsum;
	if (sv < 0.0f) sv = 0.0f;
	if (sv > 1.0f) sv = 1.0f;
	return sv;
}

/*
 * Hard shaft through a visible sky portal (window / roof hole).
 * Tries several overhead candidates — nearest-only missed ceiling holes
 * when a closer occluded outdoor portal won the pick. Returns 0/1.
 */
static float DL_HardPortalVis(const vec3_t luxelPos, const vec3_t normal, vec3_t outDir)
{
	vec3_t origin, dir;
	float d2, dist, nd, score;
	int i, k, n = 0;
	int cand[8];
	float cscores[8];
	dl_hit_t hit;

	VectorClear(outDir);
	if (dl_num_skylights < 1)
		return 0.0f;

	VectorMA(luxelPos, DL_EPS * 3.0f, normal, origin);
	for (i = 0; i < dl_num_skylights; i++) {
		const dl_light_t *L = &dl_skylights[i];
		if (!L->surf || !L->surf->plane)
			continue;
		if (r_worldmodel && (L->surf < r_worldmodel->surfaces ||
			L->surf >= r_worldmodel->surfaces + r_worldmodel->numsurfaces))
			continue;
		/* Prefer openings above the luxel (ceiling holes / shafts). */
		if (L->center[2] + 8.0f < luxelPos[2])
			continue;
		VectorSubtract(L->center, origin, dir);
		d2 = DotProduct(dir, dir);
		if (d2 < 64.0f || d2 > 2500.0f * 2500.0f)
			continue;
		dist = sqrtf(d2);
		VectorScale(dir, 1.0f / dist, dir);
		nd = DotProduct(normal, dir);
		if (nd <= 0.02f)
			continue;
		/* Score: overhead + close. dir.z rewards roof holes over side windows. */
		score = (0.35f + 0.65f * (dir[2] > 0.0f ? dir[2] : 0.0f)) * nd / (40.0f + dist);
		for (k = 0; k < n; k++) {
			if (score > cscores[k]) {
				int m;
				if (n < 8)
					n++;
				for (m = n - 1; m > k; m--) {
					cand[m] = cand[m - 1];
					cscores[m] = cscores[m - 1];
				}
				cand[k] = i;
				cscores[k] = score;
				break;
			}
		}
		if (k == n && n < 8) {
			cand[n] = i;
			cscores[n] = score;
			n++;
		}
	}

	for (k = 0; k < n; k++) {
		const dl_light_t *L = &dl_skylights[cand[k]];
		VectorSubtract(L->center, origin, dir);
		dist = VectorNormalize(dir);
		dl_stat_sun_rays++;
		if (!DL_Trace(origin, dir, DL_EPS, dist + 96.0f, &hit)) {
			dl_stat_sun_esc++;
			VectorCopy(dir, outDir);
			return 1.0f;
		}
		if (hit.sky || hit.surf == L->surf) {
			dl_stat_sun_hit++;
			VectorCopy(dir, outDir);
			return 1.0f;
		}
		/* Clear past the portal center (hit beyond opening). */
		if (hit.t >= dist - 4.0f && (hit.sky || hit.surf == L->surf ||
			DotProduct(dir, hit.normal) < -0.1f)) {
			dl_stat_sun_hit++;
			VectorCopy(dir, outDir);
			return 1.0f;
		}
	}
	return 0.0f;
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
 * Algo 104 luxel bake: pure black. Dynamic SoftDlight VPLs supply all wall light.
 */
/*
 * Hybrid product look: pure black luxels. All light comes from SoftDlights
 * fixtures + stock projectile/muzzle dlights at draw time — no SoftSunVis /
 * openSky / portal pre-bake.
 */
static void DL_ShadeLuxel(msurface_t *surf, int s, int t, vec3_t lighting)
{
	(void)surf;
	(void)s;
	(void)t;
	VectorClear(lighting);
	__sync_fetch_and_add(&dl_stat_luxels, 1);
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
 * Expand a tightly packed smax×tmax RGBA lightmap into a +1 gutter so
 * GL_LINEAR cannot sample neighboring atlas tiles. Requires light_s/t ≥ 1
 * (GL_CreateSurfaceLightmap allocates the gutter).
 */
static void DL_ExpandLightmapGutter(const unsigned *src, unsigned *dst, int smax, int tmax)
{
	int s, t, w = smax + 2;

	for (t = 0; t < tmax; t++) {
		for (s = 0; s < smax; s++)
			dst[(t + 1) * w + (s + 1)] = src[t * smax + s];
	}
	for (s = 0; s < smax; s++) {
		dst[0 * w + (s + 1)] = src[0 * smax + s];
		dst[(tmax + 1) * w + (s + 1)] = src[(tmax - 1) * smax + s];
	}
	for (t = 0; t < tmax + 2; t++) {
		dst[t * w + 0] = dst[t * w + 1];
		dst[t * w + (smax + 1)] = dst[t * w + smax];
	}
}

/*
 * Upload through the same TMU/path the world renderer uses (unit 1).
 * Clear dl_dirty after upload — leaving it set re-uploaded every surface
 * every frame and stalled the first bake pass near the end.
 */
static void DL_UploadDirtyLightmaps(void)
{
	int i;
	unsigned temp[34 * 34];
	unsigned gutter[36 * 36];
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

		/* Prefer 1-luxel gutter upload when atlas was packed with padding. */
		if (surf->light_s >= 1 && surf->light_t >= 1 &&
			surf->light_s + smax < 128 && surf->light_t + tmax < 128 &&
			(smax + 2) * (tmax + 2) <= (int)(sizeof(gutter) / 4)) {
			DL_ExpandLightmapGutter(temp, gutter, smax, tmax);
			qglTexSubImage2D(GL_TEXTURE_2D, 0,
				surf->light_s - 1, surf->light_t - 1,
				smax + 2, tmax + 2,
				GL_RGBA, GL_UNSIGNED_BYTE, gutter);
		} else {
			qglTexSubImage2D(GL_TEXTURE_2D, 0,
				surf->light_s, surf->light_t,
				smax, tmax,
				GL_RGBA, GL_UNSIGNED_BYTE, temp);
		}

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
 * Mark in-poly luxels. Caller frees. Returns NULL on OOM.
 */
static byte *DL_LuxelInsideMask(msurface_t *surf, int smax, int tmax)
{
	int s, t, size = smax * tmax;
	byte *inside;
	vec3_t pos, onplane, n;

	if (size < 1)
		return NULL;
	inside = (byte *)malloc((size_t)size);
	if (!inside)
		return NULL;
	memset(inside, 0, (size_t)size);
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
	return inside;
}

/*
 * Padding luxels sit outside the poly; shading them at a snapped center
 * still leaves bilinear stars. Dilate in-poly colors outward so atlas
 * filtering stays continuous at poly and tile edges.
 */
static void DL_FillPaddingLuxels(msurface_t *surf, int smax, int tmax)
{
	int s, t, pass, size = smax * tmax;
	byte *inside, *filled;
	float *src, *dst;
	static const int ox[4] = { 1, -1, 0, 0 };
	static const int oy[4] = { 0, 0, 1, -1 };

	if (size < 1 || !surf->dl_light)
		return;
	inside = DL_LuxelInsideMask(surf, smax, tmax);
	if (!inside)
		return;
	filled = (byte *)malloc((size_t)size);
	if (!filled) {
		free(inside);
		return;
	}
	memcpy(filled, inside, (size_t)size);

	/* Morphological dilate: each outside luxel copies from a filled neighbor. */
	for (pass = 0; pass < 6; pass++) {
		int changed = 0;
		for (t = 0; t < tmax; t++) {
			for (s = 0; s < smax; s++) {
				int i, idx = t * smax + s;
				if (filled[idx])
					continue;
				for (i = 0; i < 4; i++) {
					int ns = s + ox[i], nt = t + oy[i], nidx;
					if (ns < 0 || ns >= smax || nt < 0 || nt >= tmax)
						continue;
					nidx = nt * smax + ns;
					if (!filled[nidx])
						continue;
					src = surf->dl_light + nidx * 3;
					dst = surf->dl_light + idx * 3;
					dst[0] = src[0];
					dst[1] = src[1];
					dst[2] = src[2];
					if (surf->dl_reflect) {
						src = surf->dl_reflect + nidx * 3;
						dst = surf->dl_reflect + idx * 3;
						dst[0] = src[0];
						dst[1] = src[1];
						dst[2] = src[2];
					}
					filled[idx] = 1;
					changed = 1;
					break;
				}
			}
		}
		if (!changed)
			break;
	}
	free(filled);
	free(inside);
}

/*
 * One mild 3x3 on in-poly luxels only — AA without smearing padding gutters.
 */
static void DL_BlurLightmap(msurface_t *surf, int smax, int tmax)
{
	int s, t, ns, nt, size, rad;
	float *tmp, *src, *dst, *a, *b;
	float w, sum[3], wsum;
	byte *inside;

	size = smax * tmax;
	if (size < 2 || !surf->dl_light)
		return;
	inside = DL_LuxelInsideMask(surf, smax, tmax);
	if (!inside)
		return;
	tmp = (float *)malloc((size_t)size * 3 * sizeof(float));
	if (!tmp) {
		free(inside);
		return;
	}

	rad = 2; /* 5x5 — smooth SoftSunVis / bounce tails inside a face */
	a = surf->dl_light;
	b = tmp;
	memcpy(b, a, (size_t)size * 3 * sizeof(float));
	for (t = 0; t < tmax; t++) {
		for (s = 0; s < smax; s++) {
			if (!inside[t * smax + s])
				continue; /* leave padding for post-blur re-fill */
			sum[0] = sum[1] = sum[2] = 0.0f;
			wsum = 0.0f;
			for (nt = t - rad; nt <= t + rad; nt++) {
				if (nt < 0 || nt >= tmax)
					continue;
				for (ns = s - rad; ns <= s + rad; ns++) {
					if (ns < 0 || ns >= smax)
						continue;
					if (!inside[nt * smax + ns])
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
	free(tmp);
	free(inside);
}

/*
 * Kill SoftSunVis / bounce fireflies: luxels much brighter than their
 * in-face neighbors get clamped (no cross-surface heal zippers).
 */
static void DL_SuppressFireflies(msurface_t *surf, int smax, int tmax)
{
	int s, t, ns, nt, size;
	float *tmp, *src, *dst;
	byte *inside;

	size = smax * tmax;
	if (size < 4 || !surf->dl_light)
		return;
	inside = DL_LuxelInsideMask(surf, smax, tmax);
	if (!inside)
		return;
	tmp = (float *)malloc((size_t)size * 3 * sizeof(float));
	if (!tmp) {
		free(inside);
		return;
	}
	memcpy(tmp, surf->dl_light, (size_t)size * 3 * sizeof(float));
	for (t = 0; t < tmax; t++) {
		for (s = 0; s < smax; s++) {
			float sum = 0.0f, n = 0.0f, lum, neigh;
			if (!inside[t * smax + s])
				continue;
			src = tmp + (t * smax + s) * 3;
			lum = src[0] + src[1] + src[2];
			if (lum < 40.0f)
				continue;
			for (nt = t - 1; nt <= t + 1; nt++) {
				if (nt < 0 || nt >= tmax)
					continue;
				for (ns = s - 1; ns <= s + 1; ns++) {
					float *p;
					if (ns < 0 || ns >= smax || (ns == s && nt == t))
						continue;
					if (!inside[nt * smax + ns])
						continue;
					p = tmp + (nt * smax + ns) * 3;
					sum += p[0] + p[1] + p[2];
					n += 1.0f;
				}
			}
			if (n < 2.0f)
				continue;
			neigh = sum / n;
			if (lum > neigh * 2.2f + 30.0f) {
				float sc = (neigh * 1.65f + 20.0f) / lum;
				dst = surf->dl_light + (t * smax + s) * 3;
				dst[0] = src[0] * sc;
				dst[1] = src[1] * sc;
				dst[2] = src[2] * sc;
			}
		}
	}
	free(tmp);
	free(inside);
}

static void DL_BakeWholeSurface(msurface_t *surf)
{
	int smax, tmax, size;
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

	/* Fast black fill — SoftDlights supply all light at draw time. */
	memset(surf->dl_light, 0, (size_t)size * 3 * sizeof(float));
	__sync_fetch_and_add(&dl_stat_luxels, size);

	if (do_reflect) {
		int s, t;
		vec3_t sample;
		float *slot;
		for (t = 0; t < tmax; t++) {
			for (s = 0; s < smax; s++) {
				DL_ShadeReflectLuxel(surf, s, t, sample);
				slot = surf->dl_reflect + (t * smax + s) * 3;
				slot[0] = sample[0];
				slot[1] = sample[1];
				slot[2] = sample[2];
			}
		}
	}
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

static int DL_ThreadCount(int limit);

static void *DL_BakeSurfThread(void *arg)
{
	msurface_t *surf = (msurface_t *)arg;
	DL_BakeWholeSurface(surf);
	return NULL;
}

/*
 * Bake a batch of surfaces in parallel. BSP traces are read-only; per-surf
 * caches are disjoint; sun/luxel stats use atomics.
 */
static void DL_BakeSurfacesParallel(msurface_t **list, int count)
{
	pthread_t th[DL_MAX_THREADS];
	int started[DL_MAX_THREADS];
	int i, n, threads, base;

	if (count < 1)
		return;
	if (count == 1) {
		DL_BakeWholeSurface(list[0]);
		return;
	}
	threads = DL_ThreadCount(0);
	if (threads > count)
		threads = count;
	if (threads < 2) {
		for (i = 0; i < count; i++)
			DL_BakeWholeSurface(list[i]);
		return;
	}

	for (base = 0; base < count; base += threads) {
		n = count - base;
		if (n > threads)
			n = threads;
		memset(started, 0, sizeof(started));
		for (i = 0; i < n; i++) {
			started[i] = (pthread_create(&th[i], NULL, DL_BakeSurfThread, list[base + i]) == 0);
			if (!started[i])
				DL_BakeWholeSurface(list[base + i]);
		}
		for (i = 0; i < n; i++) {
			if (started[i])
				pthread_join(th[i], NULL);
		}
	}
}

static void DL_UpdateLightmaps(void)
{
	int i, budget, scale, baked_surfs, guard, pending;
	const int ALGO = 122; /* black hybrid: hard SoftDlights occlusion (no shade speckles) */
	static float prev_reflect = -1.0f;
	static float prev_focus = -1.0f;
	static float prev_sun_yaw = -9999.0f;
	static float prev_sun_pitch = -9999.0f;
	static int prev_debug = -1;
	msurface_t *batch[900];
	int batch_n = 0;

	if (!r_worldmodel)
		return;

	if (dl_lm_algo != ALGO) {
		dl_lm_algo = ALGO;
		DL_InvalidateLightmapBakes();
		dl_num_vpls = 0; /* force portal SoftDlight / VPL rebuild for new algo */
		dl_vpl_world = NULL;
		DL_RunLog("dynlight: rebaking lightmaps (algo %i, black hybrid)\n", ALGO);
	}

	/* Focus / debug / sun direction — rebake local slice when they change */
	{
		float f = DL_FocusRadius();
		float sy = dl_sun_yaw ? dl_sun_yaw->value : 0.0f;
		float sp = dl_sun_pitch ? dl_sun_pitch->value : 90.0f;
		int d = dl_debug ? dl_debug->integer : 0;
		if (prev_focus < 0.0f) {
			prev_focus = f;
			prev_debug = d;
			prev_sun_yaw = sy;
			prev_sun_pitch = sp;
		} else if (fabsf(f - prev_focus) > 1.0f || d != prev_debug ||
			fabsf(sy - prev_sun_yaw) > 0.05f || fabsf(sp - prev_sun_pitch) > 0.05f) {
			DL_InvalidateLightmapBakes();
			prev_focus = f;
			prev_debug = d;
			prev_sun_yaw = sy;
			prev_sun_pitch = sp;
			DL_RunLog("dynlight: focus=%.0f debug=%i sun yaw=%.0f pitch=%.0f — rebaking\n",
				f, d, sy, sp);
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

	/*
	 * Algo 104: bake is pure black — entity shadows are SoftDlights occlusion
	 * every frame, so do not thrash progressive luxels when casters move.
	 */

	scale = dl_scale ? dl_scale->integer : 4;
	if (scale < 1) scale = 1;
	if (scale > 8) scale = 8;
	/* Aggressive nearby budget so the courtyard settles in seconds.
	 * First full pass uses a larger budget so loading can finish the map. */
	budget = 64 + (8 - scale) * 20;
	if (budget < 48) budget = 48;
	if (budget > 200) budget = 200;
	if (!dl_lm_fullpass_done) {
		budget *= 4;
		if (budget > 900) budget = 900;
	}

	baked_surfs = 0;
	batch_n = 0;
	guard = r_worldmodel->numsurfaces * 4 + 16;

	while (baked_surfs + batch_n < budget && guard-- > 0) {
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
		if (size < 1 || size > 34 * 34) {
			surf->dl_baked = 1;
			surf->dl_reflect_baked = 1;
			continue;
		}
		if (batch_n < (int)(sizeof(batch) / sizeof(batch[0])))
			batch[batch_n++] = surf;
		else
			break;
	}

	/* First pass: bake whole batch on worker threads (CPU SoftSunVis). */
	if (batch_n > 0) {
		DL_BakeSurfacesParallel(batch, batch_n);
		for (i = 0; i < batch_n; i++) {
			msurface_t *surf = batch[i];
			if (!surf->dl_baked) {
				surf->dl_baked = 1;
				surf->dl_reflect_baked = 1;
				continue;
			}
			surf->cached_light[0] = -999.0f;
			baked_surfs++;
		}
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
				DL_RunLog("dl sun: yaw %.0f pitch %.0f  luxels %i lit %i (%.1f%%)  rays %i skyhit %i escape %i\n",
					dl_sun_yaw ? dl_sun_yaw->value : 0.0f,
					dl_sun_pitch ? dl_sun_pitch->value : 90.0f,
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

	/* Path mode draws every frame; never hold the loading plaque. */
	if (R_DynLightPathMode())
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

	if (!surf || !blocklights || size < 1)
		return;
	/*
	 * Black base even mid-rebake. After a sun nudge Invalidate clears
	 * dl_baked — if we skip Apply here, stock BSP lightmaps flash through
	 * until the bake finishes ("light only when I move the sun").
	 */
	if (!surf->dl_light || surf->dl_light_size != size || !surf->dl_baked) {
		memset(blocklights, 0, sizeof(float) * (size_t)size * 3);
		return;
	}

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
	float fdist, frad, fminlight, fsacc, ftacc, tnorm;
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

		/* Cheap reject when the bulb is far off the plane. */
		if ((float)fabs(fdist) >= frad)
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

		/*
		 * World-space SoftDlights falloff (algo 105): stock sd/td lightmap
		 * manhattan disagreed across abutting faces → rectangular seams /
		 * "angles messed up". Distance from luxel→bulb is continuous in world
		 * space. Entity occlusion uses the same luxel cache.
		 */
		{
			qboolean do_shadow = (dl_entity_shadows && dl_entity_shadows->integer
				&& dl_num_ents > 0);
			const vec_t *light_world = dl->origin;
			static vec3_t lux_cache[64 * 64];
			static const msurface_t *lux_surf;
			static qboolean lux_world_ok;
			int lux_n = smax * tmax;
			qboolean use_world = (lux_n > 0
				&& lux_n <= (int)(sizeof(lux_cache) / sizeof(lux_cache[0])));

			if (use_world) {
				if (lux_surf != surf) {
					qboolean xform = (currententity->origin[0] || currententity->origin[1]
						|| currententity->origin[2] || rotated);
					for (t = 0; t < tmax; t++) {
						for (s = 0; s < smax; s++) {
							vec3_t lux;
							DL_LuxelOrigin(surf, s, t, lux);
							if (xform) {
								lux_cache[t * smax + s][0] = currententity->origin[0]
									+ lux[0] * currententity->axis[0][0]
									+ lux[1] * currententity->axis[1][0]
									+ lux[2] * currententity->axis[2][0];
								lux_cache[t * smax + s][1] = currententity->origin[1]
									+ lux[0] * currententity->axis[0][1]
									+ lux[1] * currententity->axis[1][1]
									+ lux[2] * currententity->axis[2][1];
								lux_cache[t * smax + s][2] = currententity->origin[2]
									+ lux[0] * currententity->axis[0][2]
									+ lux[1] * currententity->axis[1][2]
									+ lux[2] * currententity->axis[2][2];
							} else {
								VectorCopy(lux, lux_cache[t * smax + s]);
							}
						}
					}
					lux_surf = surf;
					lux_world_ok = true;
				}
			} else {
				lux_surf = NULL;
				lux_world_ok = false;
			}

			pfBL = blocklights;
			for (t = 0, ftacc = 0; t < tmax; t++, ftacc += 16) {
				td = (int)(local[1] - ftacc);
				if (td < 0)
					td = -td;
				for (s = 0, fsacc = 0; s < smax; s++, fsacc += 16, pfBL += 3) {
					float g_bulb, g_fade, add, dist;
					vec3_t delta;

					if (lux_world_ok && lux_surf == surf) {
						VectorSubtract(lux_cache[t * smax + s], light_world, delta);
						dist = VectorLength(delta);
						if (dist >= fminlight)
							continue;
						tnorm = dist / frad;
					} else {
						/* Oversized lightmap — stock planar approx fallback. */
						sd = Q_ftol(local[0] - fsacc);
						if (sd < 0)
							sd = -sd;
						if (sd > td)
							dist = (float)(sd + (td >> 1));
						else
							dist = (float)(td + (sd >> 1));
						if (dist >= fminlight)
							continue;
						tnorm = dist / frad;
					}
					g_bulb = expf(-28.0f * tnorm * tnorm);
					g_fade = expf(-5.5f * tnorm * tnorm);
					add = frad * (8.0f * g_bulb + 0.85f * g_fade);
					if (add > 0.5f && lux_world_ok && lux_surf == surf) {
						/*
						 * Hard occlusion (skip luxel). Soft shade*=0.08 left
						 * black-hybrid walls covered in speckled "wallpaper"
						 * fireflies; hard skip keeps fixture pools clean.
						 */
						if (dist > 40.0f) {
							dl_hit_t occ;
							vec3_t dir, start;
							float reach;
							VectorSubtract(light_world, lux_cache[t * smax + s], dir);
							reach = VectorNormalize(dir);
							if (reach > 40.0f) {
								VectorMA(lux_cache[t * smax + s], 4.0f, dir, start);
								if (DL_Trace(start, dir, DL_EPS, reach - 20.0f, &occ) &&
									!occ.sky && !occ.is_entity)
									continue;
							}
						}
						if (do_shadow) {
							int bi = DL_EntityBlockerIndex(lux_cache[t * smax + s],
								light_world);
							if (bi >= 0 &&
								DL_LocalShadowApplies(&dl_ents[bi], surf, light_world))
								continue;
						}
					}
					if (add <= 0.05f)
						continue;
					pfBL[0] += add * dl->color[0];
					pfBL[1] += add * dl->color[1];
					pfBL[2] += add * dl->color[2];
				}
			}
		}
	}
	return true;
}

/*
 * Darken baked SoftSunVis luxels when an entity blocks the sun — otherwise
 * SoftDlights-only occlusion leaves sunlit floors without player/enemy shadows.
 */
static void DL_ApplyEntitySunShadows(const msurface_t *surf, float *blocklights)
{
	int s, t, smax, tmax, bi;
	vec3_t sun, origin, toward, normal;
	float *bl, lum;

	if (!surf || !blocklights || !surf->plane || dl_num_ents < 1)
		return;
	if (!dl_entity_shadows || !dl_entity_shadows->integer)
		return;

	smax = (surf->extents[0] >> 4) + 1;
	tmax = (surf->extents[1] >> 4) + 1;
	DL_SunDir(sun);
	DL_SurfNormal(surf, normal);
	bl = blocklights;
	for (t = 0; t < tmax; t++) {
		for (s = 0; s < smax; s++, bl += 3) {
			lum = bl[0] + bl[1] + bl[2];
			if (lum < 24.0f)
				continue;
			DL_LuxelOrigin(surf, s, t, origin);
			VectorMA(origin, DL_EPS * 3.0f, normal, origin);
			VectorMA(origin, 720.0f, sun, toward);
			bi = DL_EntityBlockerIndex(origin, toward);
			if (bi < 0)
				continue;
			if (!DL_LocalShadowApplies(&dl_ents[bi], surf, toward))
				continue;
			bl[0] *= 0.18f;
			bl[1] *= 0.18f;
			bl[2] *= 0.18f;
		}
	}
}

void R_DynLightEntityShadows(const msurface_t *surf, float *blocklights)
{
	DL_ApplyEntitySunShadows(surf, blocklights);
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
	float aspect;
	qboolean path_mode, hybrid;

	scale = dl_scale->integer;
	if (scale < 1) scale = 1;
	if (scale > 8) scale = 8;

	path_mode = R_DynLightPathMode();
	hybrid = (dl_mode && dl_mode->integer == 1);
	/*
	 * Path quality is dl_scale (1=ultra … 8=fast). Remap only the cheapest
	 * presets so "fast/low" stay playable; do NOT force ultra up to scale 3
	 * (that + independent max_w/max_h crushed aspect and looked "tilted").
	 */
	if (path_mode) {
		if (scale >= 8)
			scale = 4;
		else if (scale >= 6)
			scale = 3;
		max_w = 960;
		max_h = 540;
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

	/* Keep framebuffer aspect = window aspect when hitting max bounds. */
	aspect = (float)r_newrefdef.width / (float)(r_newrefdef.height > 0 ? r_newrefdef.height : 1);
	if (aspect < 0.25f) aspect = 0.25f;
	if (aspect > 4.0f) aspect = 4.0f;
	if (dl_w > max_w) {
		dl_w = max_w;
		dl_h = (int)((float)dl_w / aspect + 0.5f);
	}
	if (dl_h > max_h) {
		dl_h = max_h;
		dl_w = (int)((float)dl_h * aspect + 0.5f);
	}
	if (dl_w > max_w) {
		dl_w = max_w;
		dl_h = (int)((float)dl_w / aspect + 0.5f);
	}
	if (dl_w < 40) dl_w = 40;
	if (dl_h < 22) dl_h = 22;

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

/*
 * Additive lightmap boost — MODULATE alone can't blow out dark rust textures.
 * Black luxels add nothing; fullbright sun/portal luxels wash toward white.
 */
static void R_DynLightDrawSunAdd(void)
{
	int i;

	if (!R_DynLightActive() || !r_worldmodel || !gl_state.lightmap_textures)
		return;

	qglDepthMask(GL_FALSE);
	qglDepthFunc(GL_EQUAL);
	qglEnable(GL_BLEND);
	qglBlendFunc(GL_ONE, GL_ONE);
	qglDisable(GL_ALPHA_TEST);

	GL_EnableMultitexture(false);
	GL_TexEnv(GL_MODULATE);
	/* Hot daylight boost on top of the modulate pass */
	qglColor3f(1.35f, 1.30f, 1.25f);

	for (i = 0; i < r_worldmodel->numsurfaces; i++) {
		msurface_t *surf = r_worldmodel->surfaces + i;
		glpoly_t *p;
		float *v;
		int n, j;

		if (surf->visframe != r_framecount)
			continue;
		if (!surf->dl_baked || !surf->dl_light || !surf->polys)
			continue;
		if (!DL_SurfNeedsBake(surf))
			continue;

		GL_Bind(gl_state.lightmap_textures + surf->lightmaptexturenum);
		p = surf->polys;
		n = p->numverts;
		v = p->verts[0];
		qglBegin(GL_POLYGON);
		for (j = 0; j < n; j++, v += VERTEXSIZE) {
			qglTexCoord2f(v[5], v[6]);
			qglVertex3fv(v);
		}
		qglEnd();
	}

	qglColor4fv(colorWhite);
	qglBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
	qglDisable(GL_BLEND);
	qglDepthFunc(GL_LEQUAL);
	qglDepthMask(GL_TRUE);
}

void R_DynLightPostFrame(void)
{
	R_DynLightDrawReflect();
	/* SunAdd disabled — full lightmap additive + atlas bleed fractured walls */
	(void)R_DynLightDrawSunAdd;
}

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
	/* GPU BVH already includes weapon/monsters/items; CPU fallback rasters them. */
	if (!used_gpu)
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
		int ent_n = dl_num_ents, ent_tris = 0;
		if (r_speeds->integer || ((dl_log && dl_log->integer) && now - report_ms > 2000)) {
#ifdef __APPLE__
			if (used_gpu)
				DL_GPU_GetFrameEntStats(&ent_n, &ent_tris);
#endif
			DL_RunLog("rt path: %s  %ix%i  %i ms  spp %i  lights %i  ents %i  etris %i  bounce %i  scale %i\n",
				used_gpu ? "GPU" : "CPU",
				dl_w, dl_h, t1 - t0,
				dl_spp ? dl_spp->integer : 1,
				dl_num_lights, ent_n, ent_tris,
				dl_bounces ? dl_bounces->integer : 0,
				dl_scale ? dl_scale->integer : 0);
			report_ms = now;
		}
	}

	return true;
}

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
	static int warned_mode = -1;
	int mode = dl_mode ? dl_mode->integer : 0;

	if (!R_DynLightEnabled()) {
		if (was_active) {
			DL_ForceStockLightmaps();
			Com_Printf("dynlight: restored stock lightmaps\n");
			was_active = false;
		}
		return false;
	}
	was_active = true;

	/* Path ↔ hybrid switch must drop stale SoftSunVis / path buffers. */
	if (warned_mode >= 0 && warned_mode != mode) {
		DL_InvalidateLightmapBakes();
		dl_lm_algo = 0;
		dl_first_frame = 1;
		DL_RunLog("dynlight: mode %i → %i — rebaking\n", warned_mode, mode);
	}

	if (!warned || warned_mode != mode) {
		if (mode >= 2)
			DL_RunLog("dynlight: path trace  gpu=%s  scale=%i  spp=%i  bounce=%i\n",
#ifdef __APPLE__
				(dl_gpu && dl_gpu->integer && DL_GPU_Active()) ? "Metal" : "off",
#else
				"off",
#endif
				dl_scale ? dl_scale->integer : 0,
				dl_spp ? dl_spp->integer : 1,
				dl_bounces ? dl_bounces->integer : 0);
		else
			DL_RunLog("dynlight: black hybrid  gpu=%s  scale=%i  reflect=%.2f\n",
#ifdef __APPLE__
				(dl_gpu && dl_gpu->integer && DL_GPU_Active()) ? "Metal" : "off",
#else
				"off",
#endif
				dl_scale ? dl_scale->integer : 0,
				dl_reflect ? dl_reflect->value : 0.0f);
		warned = true;
		warned_mode = mode;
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

	/* Path mode always needs entity AABBs for CPU fallback; hybrid shadows optional. */
	if (R_DynLightPathMode() || (dl_entity_shadows && dl_entity_shadows->integer))
		DL_CollectEntities();
	else
		dl_num_ents = 0;

	/* World entity at origin 0 — SoftDlights / path helpers need currententity */
	{
		static entity_t dl_worldent;
		memset(&dl_worldent, 0, sizeof(dl_worldent));
		currententity = &dl_worldent;
	}

	if (R_DynLightPathMode())
		return DL_PathTraceFrame();

	/* After R_PushDlights, before R_DrawWorld — fixture pools on crushed bake */
	DL_PushEmitDlights();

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
	/*
	 * DynLightFrame runs after R_SetupFrame (r_framecount already advanced).
	 * Stock PushDlights set r_dlightframecount = old+1 which equals the new
	 * frame — keep that. If Push was skipped (flashblend), sync explicitly.
	 */
	if (r_dlightframecount != r_framecount)
		r_dlightframecount = r_framecount;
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

/*
 * Merge a candidate VPL into the cache (nearest within merge radius wins).
 */
static void DL_AddVpl(const vec3_t origin, float energy, float r, float g, float b)
{
	int i, best = -1;
	float best_d2 = 40.0f * 40.0f;

	if (energy < 0.05f)
		return;
	for (i = 0; i < dl_num_vpls; i++) {
		vec3_t d;
		float d2;
		VectorSubtract(origin, dl_vpls[i].origin, d);
		d2 = DotProduct(d, d);
		if (d2 < best_d2) {
			best_d2 = d2;
			best = i;
		}
	}
	if (best >= 0) {
		dl_vpl_t *V = &dl_vpls[best];
		float w0 = V->energy, w1 = energy, wsum = w0 + w1;
		if (wsum > 1e-4f) {
			V->origin[0] = (V->origin[0] * w0 + origin[0] * w1) / wsum;
			V->origin[1] = (V->origin[1] * w0 + origin[1] * w1) / wsum;
			V->origin[2] = (V->origin[2] * w0 + origin[2] * w1) / wsum;
			V->r = (V->r * w0 + r * w1) / wsum;
			V->g = (V->g * w0 + g * w1) / wsum;
			V->b = (V->b * w0 + b * w1) / wsum;
		}
		V->energy = wsum;
		if (V->energy > 8.0f)
			V->energy = 8.0f;
		return;
	}
	if (dl_num_vpls >= DL_MAX_VPLS) {
		/* Replace weakest */
		best = 0;
		for (i = 1; i < dl_num_vpls; i++) {
			if (dl_vpls[i].energy < dl_vpls[best].energy)
				best = i;
		}
		if (energy <= dl_vpls[best].energy)
			return;
		VectorCopy(origin, dl_vpls[best].origin);
		dl_vpls[best].energy = energy;
		dl_vpls[best].r = r;
		dl_vpls[best].g = g;
		dl_vpls[best].b = b;
		return;
	}
	VectorCopy(origin, dl_vpls[dl_num_vpls].origin);
	dl_vpls[dl_num_vpls].energy = energy;
	dl_vpls[dl_num_vpls].r = r;
	dl_vpls[dl_num_vpls].g = g;
	dl_vpls[dl_num_vpls].b = b;
	dl_num_vpls++;
}

/*
 * Place a SoftDlight under a sky portal so MarkLights reaches the FLOOR.
 * Early versions stopped on the ceiling lip (short hit along emit) and only
 * lit the panels around the hole — floor stayed black.
 */
static void DL_PortalIndoorPoint(const dl_light_t *P, const vec3_t emit, vec3_t out)
{
	vec3_t dir, origin, down;
	dl_hit_t hit;
	float drop;

	/* Prefer a straight drop to the floor under the opening. */
	VectorSet(down, 0.0f, 0.0f, -1.0f);
	VectorMA(P->center, 12.0f, down, origin);
	if (DL_Trace(origin, down, DL_EPS, 1600.0f, &hit) && !hit.sky && hit.t > 40.0f) {
		/*
		 * Place deep in the shaft (65% toward floor) so SoftDlight radius
		 * covers floor + lower walls, not just the ceiling lip.
		 */
		VectorMA(origin, hit.t * 0.65f, down, out);
		return;
	}

	VectorCopy(emit, dir);
	VectorNormalize(dir);
	if (dir[2] > -0.55f)
		dir[2] = -0.85f;
	VectorNormalize(dir);

	VectorMA(P->center, 12.0f, dir, origin);
	if (DL_Trace(origin, dir, DL_EPS, 1600.0f, &hit) && !hit.sky && hit.t > 40.0f) {
		/* Skip shallow lip hits — keep going toward a real floor. */
		if (hit.t < 64.0f && hit.normal[2] < 0.35f) {
			vec3_t deeper;
			dl_hit_t hit2;
			VectorMA(hit.pos, 8.0f, dir, deeper);
			if (DL_Trace(deeper, dir, DL_EPS, 1400.0f, &hit2) && !hit2.sky && hit2.t > 32.0f) {
				VectorMA(deeper, hit2.t * 0.60f, dir, out);
				return;
			}
		}
		VectorMA(origin, hit.t * 0.65f, dir, out);
		return;
	}
	drop = 160.0f + sqrtf(P->area) * 0.45f;
	if (drop > 360.0f)
		drop = 360.0f;
	VectorMA(P->center, drop, down, out);
}

/*
 * Algo 106: brighter VPLs + indoor portal placement so ceiling holes light
 * the floor. Each portal seeds a SoftDlight in the room, then sun-aligned
 * rays spawn hit VPLs + one bounce.
 */
static void DL_RebuildVpls(void)
{
	vec3_t sun, emit, origin, dir, bounce, portal_vpl;
	dl_hit_t hit, hit2;
	unsigned seed = 0xA99C001u;
	int i, b, rays_left, portals_used = 0, hits = 0;
	float yaw = dl_sun_yaw ? dl_sun_yaw->value : 0.0f;
	float pitch = dl_sun_pitch ? dl_sun_pitch->value : 90.0f;
	float skyadd = (dl_skylight && dl_skylight->value > 0.0f) ? dl_skylight->value : 3.0f;
	/* Warm morning sun tint — slightly boosted for SoftDlights color mul */
	const float sr = 1.15f, sg = 1.05f, sb = 0.90f;

	dl_num_vpls = 0;
	dl_vpl_world = r_worldmodel;
	dl_vpl_yaw = yaw;
	dl_vpl_pitch = pitch;
	if (!r_worldmodel || dl_num_skylights < 1)
		return;

	DL_SunDir(sun);
	/* Light travels opposite SoftSunVis (which traces toward the sun). */
	emit[0] = -sun[0];
	emit[1] = -sun[1];
	emit[2] = -sun[2];

	rays_left = DL_VPL_PRIMARY_RAYS;
	for (i = 0; i < dl_num_skylights && rays_left > 0; i++) {
		const dl_light_t *P = &dl_skylights[i];
		int nray, ri;
		float portal_w;

		/* Prefer mid-size openings; skip tiny scraps. */
		if (P->area < 24.0f)
			continue;
		portal_w = P->area;
		if (portal_w > 4000.0f)
			portal_w = 4000.0f;

		/*
		 * Trace from under the opening (not the sky brush), but do NOT
		 * seed a mid-air SoftDlight there — that hangs over the player
		 * and reads as a torch. Only surface-hit VPLs get pushed.
		 */
		DL_PortalIndoorPoint(P, emit, portal_vpl);

		nray = 2 + (int)(portal_w / 500.0f);
		if (nray > 6)
			nray = 6;
		if (nray > rays_left)
			nray = rays_left;

		for (ri = 0; ri < nray; ri++) {
			float jx = (DL_Frand(&seed) - 0.5f) * 0.28f;
			float jy = (DL_Frand(&seed) - 0.5f) * 0.28f;
			float jz = (DL_Frand(&seed) - 0.5f) * 0.16f;
			float nd, energy, dist;

			dir[0] = emit[0] + jx;
			dir[1] = emit[1] + jy;
			dir[2] = emit[2] + jz;
			/* Bias downward so floors under ceiling holes get hits */
			dir[2] -= 0.35f;
			VectorNormalize(dir);
			/* Start from the indoor portal point, not the sky brush center. */
			VectorCopy(portal_vpl, origin);
			VectorMA(origin, 4.0f, dir, origin);
			__sync_fetch_and_add(&dl_stat_sun_rays, 1);
			if (!DL_Trace(origin, dir, DL_EPS, 2500.0f, &hit))
				continue;
			/* Models absorb primary rays — no VPL through / on entities. */
			if (hit.sky || hit.is_entity || !hit.surf || !hit.surf->plane)
				continue;
			nd = -DotProduct(hit.normal, dir);
			if (nd < 0.05f)
				continue;
			dist = hit.t;
			/* Hot hit VPLs — SoftDlight pools that read as RT surface light */
			energy = (0.70f + 0.60f * nd) * skyadd * 6.0f;
			energy /= (1.0f + dist * 0.0020f + dist * dist * 0.0000015f);
			if (energy > 8.0f)
				energy = 8.0f;
			{
				vec3_t vpl_pos;
				VectorMA(hit.pos, DL_EPS * 8.0f, hit.normal, vpl_pos);
				DL_AddVpl(vpl_pos, energy, sr, sg, sb);
				hits++;
			}

			/* One bounce: hemisphere rays → fill walls */
			for (b = 0; b < DL_VPL_BOUNCE_RAYS; b++) {
				float u = DL_Frand(&seed);
				float v = DL_Frand(&seed);
				float z = 0.20f + 0.80f * u;
				float phi = v * (float)(2.0 * M_PI);
				float xy = sqrtf(1.0f - z * z);
				float bnd, benergy;
				vec3_t bpos;

				bounce[0] = hit.normal[0] * z + xy * cosf(phi);
				bounce[1] = hit.normal[1] * z + xy * sinf(phi);
				bounce[2] = hit.normal[2] * z;
				VectorNormalize(bounce);
				bnd = DotProduct(hit.normal, bounce);
				if (bnd < 0.10f)
					continue;
				VectorMA(hit.pos, DL_EPS * 8.0f, hit.normal, bpos);
				__sync_fetch_and_add(&dl_stat_sun_rays, 1);
				if (!DL_Trace(bpos, bounce, DL_EPS, 720.0f, &hit2))
					continue;
				if (hit2.sky || hit2.is_entity || !hit2.surf || !hit2.surf->plane)
					continue;
				bnd = -DotProduct(hit2.normal, bounce);
				if (bnd < 0.05f)
					continue;
				benergy = energy * 0.70f * bnd;
				benergy /= (1.0f + hit2.t * 0.004f);
				if (benergy > 7.0f)
					benergy = 7.0f;
				VectorMA(hit2.pos, DL_EPS * 8.0f, hit2.normal, bpos);
				DL_AddVpl(bpos, benergy, sr * 0.95f, sg * 0.98f, sb * 1.05f);
				hits++;
			}
			rays_left--;
		}
		portals_used++;
	}

	DL_RunLog("dynlight: VPL rebuild %i pools (%i hits) from %i portals (%i primary rays)\n",
		dl_num_vpls, hits, portals_used, DL_VPL_PRIMARY_RAYS - rays_left);
}

static void DL_EnsureVpls(void)
{
	float yaw = dl_sun_yaw ? dl_sun_yaw->value : 0.0f;
	float pitch = dl_sun_pitch ? dl_sun_pitch->value : 90.0f;

	if (!r_worldmodel)
		return;
	if (dl_vpl_world != r_worldmodel ||
		fabsf(yaw - dl_vpl_yaw) > 0.05f ||
		fabsf(pitch - dl_vpl_pitch) > 0.05f ||
		dl_num_vpls < 1) {
		DL_RebuildVpls();
	}
}

/*
 * Light THROUGH a sky portal: SoftDlights on the floor/walls the sun actually
 * hits under the opening — never a mid-air bulb over the player.
 */
static int DL_PushPortalShaftHits(void)
{
	vec3_t sun, emit, origin, dir, pos, down;
	dl_hit_t hit;
	int i, ri, pushed = 0;
	int porder[24];
	float pscore[24];
	int pn = 0;
	unsigned seed = 0xC311Fu + (unsigned)(r_origin[0] * 3.0f) + (unsigned)(r_origin[1] * 7.0f);
	float skyadd = (dl_skylight && dl_skylight->value > 0.0f) ? dl_skylight->value : 3.0f;

	DL_SunDir(sun);
	emit[0] = -sun[0];
	emit[1] = -sun[1];
	emit[2] = -sun[2];
	VectorSet(down, 0.0f, 0.0f, -1.0f);

	for (i = 0; i < dl_num_skylights && pn < 24; i++) {
		const dl_light_t *P = &dl_skylights[i];
		vec3_t d;
		float dist, xy, score;
		if (P->area < 24.0f || P->area > 120000.0f)
			continue;
		VectorSubtract(P->center, r_origin, d);
		dist = VectorLength(d);
		if (dist < 1.0f || dist > 1600.0f)
			continue;
		xy = sqrtf(d[0] * d[0] + d[1] * d[1]);
		score = dist / (1.0f + P->area * 0.0005f);
		/* Prefer openings above the player, especially XY-near (this shaft). */
		if (P->center[2] > r_origin[2] + 24.0f) {
			score *= 0.15f;
			if (xy < 220.0f)
				score *= 0.25f;
		}
		porder[pn] = i;
		pscore[pn] = score;
		pn++;
	}
	for (i = 0; i < pn; i++) {
		int j;
		for (j = i + 1; j < pn; j++) {
			if (pscore[j] < pscore[i]) {
				float fs = pscore[i];
				int ii = porder[i];
				pscore[i] = pscore[j];
				porder[i] = porder[j];
				pscore[j] = fs;
				porder[j] = ii;
			}
		}
	}

	for (i = 0; i < pn && i < 8 && pushed < 16; i++) {
		const dl_light_t *P = &dl_skylights[porder[i]];
		int nrays;
		float span;

		if (r_newrefdef.num_dlights >= MAX_DLIGHTS - 2)
			break;

		/* Start just indoors under the sky brush. */
		VectorMA(P->center, 20.0f, down, origin);

		/*
		 * Guaranteed floor SoftDlight under the hole — short shafts used to
		 * be rejected (hit.t < 72) so the floor stayed black while sky showed.
		 */
		if (DL_Trace(origin, down, DL_EPS, 1600.0f, &hit) &&
			!hit.sky && !hit.is_entity && hit.surf && hit.surf->plane &&
			hit.t > 24.0f && hit.normal[2] > 0.35f) {
			float intens;
			VectorMA(hit.pos, 10.0f, hit.normal, pos);
			intens = 240.0f + skyadd * 50.0f + P->area * 0.02f;
			if (intens > 400.0f)
				intens = 400.0f;
			DL_PushOneDlight(pos, intens, 1.12f, 1.05f, 0.92f);
			pushed++;
		}

		/* Sun-angled rays across the opening → more floor/wall pools. */
		span = sqrtf(P->area) * 0.35f;
		if (span > 96.0f)
			span = 96.0f;
		nrays = 5 + (P->area > 600.0f ? 3 : 0);
		for (ri = 0; ri < nrays && pushed < 16; ri++) {
			float jx = (DL_Frand(&seed) - 0.5f) * span;
			float jy = (DL_Frand(&seed) - 0.5f) * span;
			float jz = (DL_Frand(&seed) - 0.5f) * 0.30f;
			float nd, intens;
			vec3_t start;
			if (r_newrefdef.num_dlights >= MAX_DLIGHTS)
				break;
			start[0] = origin[0] + jx;
			start[1] = origin[1] + jy;
			start[2] = origin[2];
			dir[0] = emit[0] + jz;
			dir[1] = emit[1] + (DL_Frand(&seed) - 0.5f) * 0.30f;
			dir[2] = emit[2] - 0.45f;
			VectorNormalize(dir);
			if (!DL_Trace(start, dir, DL_EPS, 1600.0f, &hit))
				continue;
			if (hit.sky || hit.is_entity || !hit.surf || !hit.surf->plane)
				continue;
			if (hit.t < 24.0f)
				continue;
			nd = -DotProduct(hit.normal, dir);
			if (nd < 0.08f)
				continue;
			/* Floors preferred; allow lower walls that face the shaft. */
			if (hit.normal[2] < -0.2f)
				continue;
			VectorMA(hit.pos, 10.0f, hit.normal, pos);
			intens = 200.0f + skyadd * 45.0f * nd;
			intens /= (1.0f + hit.t * 0.0010f);
			if (hit.normal[2] > 0.55f)
				intens *= 1.30f;
			if (intens > 380.0f)
				intens = 380.0f;
			DL_PushOneDlight(pos, intens, 1.10f, 1.04f, 0.94f);
			pushed++;
		}
	}
	return pushed;
}

/*
 * Outdoor sun SoftDlights: open sky is filtered as a giant shell, so courtyard
 * buildings stay black. Cast sun rays onto surfaces and place SoftDlight pools
 * on sunlit hits (on the building — not a player-follow bulb).
 */
static int DL_PushOutdoorSunDlights(void)
{
	vec3_t sun, emit, origin, dir, pos, upcheck;
	dl_hit_t hit, skyhit;
	int i, pushed = 0;
	/* Grid in a plane facing the sun — only when the player is outdoors */
	static const float ox[] = {
		0.0f,  180.0f, -180.0f,  180.0f, -180.0f,
		360.0f, -360.0f, 0.0f, 0.0f,  90.0f, -90.0f, 270.0f, -270.0f,
		120.0f, -120.0f, 240.0f
	};
	static const float oy[] = {
		0.0f,  180.0f,  180.0f, -180.0f, -180.0f,
		0.0f, 0.0f, 360.0f, -360.0f, 90.0f, 90.0f, -90.0f, -90.0f,
		200.0f, 200.0f, -200.0f
	};
	const int nsamp = (int)(sizeof(ox) / sizeof(ox[0]));
	float skyadd = (dl_skylight && dl_skylight->value > 0.0f) ? dl_skylight->value : 3.0f;

	/*
	 * True outdoors only. Under a ceiling hole upward also hits sky — that
	 * path placed SoftDlights around the player (torch at your feet). Shaft
	 * lighting is DL_PushPortalShaftHits; skip outdoor if a portal is above.
	 */
	VectorCopy(r_origin, upcheck);
	upcheck[2] += 16.0f;
	{
		vec3_t updir = {0.0f, 0.0f, 1.0f};
		int pi;
		if (!DL_Trace(upcheck, updir, DL_EPS, DL_MAX_DIST, &skyhit) || !skyhit.sky)
			return 0;
		for (pi = 0; pi < dl_num_skylights; pi++) {
			const dl_light_t *P = &dl_skylights[pi];
			float dx, dy, xy, rad;
			if (P->center[2] < r_origin[2] + 16.0f)
				continue;
			dx = P->center[0] - r_origin[0];
			dy = P->center[1] - r_origin[1];
			xy = sqrtf(dx * dx + dy * dy);
			rad = sqrtf(P->area) * 0.55f + 80.0f;
			if (rad > 280.0f)
				rad = 280.0f;
			if (xy < rad)
				return 0; /* standing under / in a shaft opening */
		}
	}

	DL_SunDir(sun);
	emit[0] = -sun[0];
	emit[1] = -sun[1];
	emit[2] = -sun[2];

	for (i = 0; i < nsamp && pushed < 8; i++) {
		float nd, intens;
		vec3_t right, up, sample;
		if (r_newrefdef.num_dlights >= MAX_DLIGHTS - 2)
			break;

		/* Build a sun-facing sample point near the player. */
		right[0] = -sun[1]; right[1] = sun[0]; right[2] = 0.0f;
		if (VectorNormalize(right) < 0.1f) {
			right[0] = 1.0f; right[1] = 0.0f; right[2] = 0.0f;
		}
		up[0] = sun[1] * right[2] - sun[2] * right[1];
		up[1] = sun[2] * right[0] - sun[0] * right[2];
		up[2] = sun[0] * right[1] - sun[1] * right[0];
		VectorNormalize(up);

		VectorCopy(r_origin, sample);
		VectorMA(sample, ox[i], right, sample);
		VectorMA(sample, oy[i] * 0.55f, up, sample);
		sample[2] += 24.0f;

		/* Fire from far toward the sun, along emit into the world. */
		VectorMA(sample, -1400.0f, emit, origin);
		VectorCopy(emit, dir);
		if (!DL_Trace(origin, dir, DL_EPS, 2800.0f, &hit))
			continue;
		if (hit.sky || hit.is_entity || !hit.surf || !hit.surf->plane)
			continue;
		nd = -DotProduct(hit.normal, dir);
		if (nd < 0.12f)
			continue;
		/* Must see open sky back toward the sun. */
		VectorMA(hit.pos, DL_EPS * 8.0f, hit.normal, pos);
		if (DL_Trace(pos, sun, DL_EPS, DL_MAX_DIST, &skyhit) && !skyhit.sky)
			continue;

		VectorMA(hit.pos, 12.0f, hit.normal, pos);
		/* Hot pools — SoftDlights are the only outdoor light on black bake. */
		intens = 280.0f + skyadd * 70.0f * nd;
		if (intens > 480.0f)
			intens = 480.0f;
		DL_PushOneDlight(pos, intens, 1.10f, 1.04f, 0.92f);
		pushed++;
	}
	return pushed;
}

/*
 * Find sky through a ceiling hole near the player (portal list often drops
 * the giant outdoor shell that the hole opens into), then SoftDlight the
 * FLOOR under that opening — not a mid-air torch on the player.
 */
static int DL_PushHoleFloorDlights(void)
{
	vec3_t origin, dir, pos, sun, emit;
	dl_hit_t skyhit, floorhit;
	int k, pushed = 0;
	float skyadd = (dl_skylight && dl_skylight->value > 0.0f) ? dl_skylight->value : 3.0f;
	/* Aim around zenith + a bit toward the view so offset holes count. */
	static const float hx[] = {
		0.0f, 0.25f, -0.25f, 0.0f, 0.0f, 0.40f, -0.40f, 0.30f, -0.30f, 0.55f, -0.55f
	};
	static const float hy[] = {
		0.0f, 0.0f, 0.0f, 0.25f, -0.25f, 0.30f, -0.30f, 0.40f, -0.40f, 0.0f, 0.0f
	};

	DL_SunDir(sun);
	emit[0] = -sun[0];
	emit[1] = -sun[1];
	emit[2] = -sun[2];

	VectorCopy(r_origin, origin);
	origin[2] += 24.0f;

	for (k = 0; k < 11 && pushed < 6; k++) {
		float intens;
		if (r_newrefdef.num_dlights >= MAX_DLIGHTS - 2)
			break;
		dir[0] = hx[k];
		dir[1] = hy[k];
		dir[2] = 1.0f;
		/* Bias first samples toward look direction for the hole you're facing. */
		if (k < 3) {
			dir[0] += viewAxis[0][0] * 0.35f;
			dir[1] += viewAxis[0][1] * 0.35f;
			dir[2] += viewAxis[0][2] * 0.15f;
			if (dir[2] < 0.35f)
				dir[2] = 0.35f;
		}
		VectorNormalize(dir);
		if (!DL_Trace(origin, dir, DL_EPS, DL_MAX_DIST, &skyhit))
			continue;
		if (!skyhit.sky || skyhit.t < 48.0f)
			continue;

		/* From just under the sky hit, drop to the floor (and sun-angled). */
		VectorMA(skyhit.pos, -12.0f, dir, pos);
		if (DL_Trace(pos, emit, DL_EPS, 1600.0f, &floorhit) &&
			!floorhit.sky && !floorhit.is_entity && floorhit.surf &&
			floorhit.t > 32.0f && floorhit.normal[2] > 0.35f) {
			VectorMA(floorhit.pos, 10.0f, floorhit.normal, pos);
			intens = 280.0f + skyadd * 55.0f;
			if (intens > 420.0f)
				intens = 420.0f;
			DL_PushOneDlight(pos, intens, 1.12f, 1.05f, 0.90f);
			pushed++;
			continue;
		}
		{
			vec3_t down = { 0.0f, 0.0f, -1.0f };
			if (DL_Trace(pos, down, DL_EPS, 1600.0f, &floorhit) &&
				!floorhit.sky && !floorhit.is_entity && floorhit.surf &&
				floorhit.t > 32.0f && floorhit.normal[2] > 0.35f) {
				VectorMA(floorhit.pos, 10.0f, floorhit.normal, pos);
				intens = 260.0f + skyadd * 50.0f;
				if (intens > 400.0f)
					intens = 400.0f;
				DL_PushOneDlight(pos, intens, 1.10f, 1.04f, 0.92f);
				pushed++;
			}
		}
	}
	return pushed;
}

/*
 * Hybrid emit: SURF_LIGHT fixture SoftDlights only. Stock projectile/muzzle
 * dlights arrive via R_PushDlights. No sun/shaft SoftDlights — bake is black.
 */
static void DL_PushEmitDlights(void)
{
	int i, j, added = 0;
	int best[20];
	float best_score[20];
	int nbest = 0;
	const float fix_r = 1.00f, fix_g = 0.38f, fix_b = 0.10f;
	int fixture_slots = 12;

	if (!r_worldmodel)
		return;

	for (i = 0; i < 20; i++) {
		best[i] = -1;
		best_score[i] = 1e12f;
	}

	for (i = 0; i < dl_num_lights; i++) {
		const dl_light_t *L = &dl_lights[i];
		vec3_t d;
		float dist, facing, score;
		int placed = 0;
		VectorSubtract(L->center, r_origin, d);
		dist = VectorLength(d);
		if (dist < 1.0f || dist > 38400.0f)
			continue;
		VectorScale(d, 1.0f / dist, d);
		facing = DotProduct(d, viewAxis[0]);
		if (facing < -0.05f && dist > 350.0f)
			continue;
		score = dist / (0.40f + (facing > 0.0f ? facing : 0.0f));
		for (j = 0; j < nbest; j++) {
			if (score < best_score[j]) {
				int m;
				if (nbest < fixture_slots)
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
		if (!placed && nbest < fixture_slots) {
			best[nbest] = i;
			best_score[nbest] = score;
			nbest++;
		}
	}

	for (i = 0; i < nbest; i++) {
		DL_PushOneDlight(dl_lights[best[i]].center, 110.0f, fix_r, fix_g, fix_b);
		added++;
	}

	if (added && r_speeds && r_speeds->integer)
		Com_Printf("dl emit SoftDlights fix=%i\n", added);
	{
		static int last_logged_fix = -1;
		if (added && added != last_logged_fix) {
			last_logged_fix = added;
			DL_RunLog("dl emit SoftDlights fix=%i (black hybrid)\n", added);
		}
	}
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
		float dist = (float)Distance(p, dl->origin);
		add = dl->intensity - dist;
		if (add <= 0.0f)
			continue;
		/* Same world occlude as SoftDlights — no through-wall weapon torch. */
		if (dist > 40.0f) {
			dl_hit_t occ;
			vec3_t dir, start;
			float reach;
			VectorSubtract(dl->origin, p, dir);
			reach = VectorNormalize(dir);
			if (reach > 40.0f) {
				VectorMA(p, 4.0f, dir, start);
				if (DL_Trace(start, dir, DL_EPS, reach - 20.0f, &occ) &&
					!occ.sky && !occ.is_entity)
					continue;
			}
		}
		{
			float t = 1.0f - add / dl->intensity;
			float g_bulb = expf(-28.0f * t * t);
			float g_fade = expf(-5.5f * t * t);
			add = dl->intensity * (8.0f * g_bulb + 0.85f * g_fade) * ONEDIV256;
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
			{
				float g_bulb = expf(-28.0f * tnorm * tnorm);
				float g_fade = expf(-5.5f * tnorm * tnorm);
				peak = frad * (8.0f * g_bulb + 0.85f * g_fade) * ONEDIV255;
			}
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
	dl_sun_yaw = Cvar_Get("dl_sun_yaw", "0", CVAR_ARCHIVE);
	dl_sun_pitch = Cvar_Get("dl_sun_pitch", "90", CVAR_ARCHIVE); /* overhead */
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
	Cmd_AddCommand("dl_sun_left", DL_SunLeft_f);
	Cmd_AddCommand("dl_sun_right", DL_SunRight_f);
	Cmd_AddCommand("dl_sun_higher", DL_SunHigher_f);
	Cmd_AddCommand("dl_sun_lower", DL_SunLower_f);
	Cmd_AddCommand("dl_sun_top", DL_SunTop_f);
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
	DL_RunLog("dynlight: sun yaw=%.0f pitch=%.0f  (KP4/6 yaw, KP8/2 pitch, KP5/F8 top)\n",
		dl_sun_yaw->value, dl_sun_pitch->value);
}

void R_DynLightShutdown(void)
{
	Cmd_RemoveCommand("dl_sun_left");
	Cmd_RemoveCommand("dl_sun_right");
	Cmd_RemoveCommand("dl_sun_higher");
	Cmd_RemoveCommand("dl_sun_lower");
	Cmd_RemoveCommand("dl_sun_top");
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
