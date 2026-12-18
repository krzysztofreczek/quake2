/*
 * Dynamic lightmap bake settings menu.
 *
 * Applies immediately (no vid restart). Values are archived cvars.
 */
#include "ui_local.h"

static menuframework_s	s_dl_menu;

static menulist_s		s_dl_enable_box;
static menulist_s		s_dl_mode_box;
static menulist_s		s_dl_quality_box;
static menuslider_s		s_dl_lightscale_slider;
static menuslider_s		s_dl_skylight_slider;
static menuslider_s		s_dl_reflect_slider;
static menulist_s		s_dl_entity_light_box;
static menulist_s		s_dl_weapon_light_box;
static menulist_s		s_dl_entity_shadows_box;
static menulist_s		s_dl_threads_box;
static menulist_s		s_dl_gpu_box;
static menuaction_s		s_dl_defaults_action;

/* UI index 0 -> dl_mode 0 (hybrid), UI index 1 -> dl_mode 2 (path) */
static const int dl_mode_cvals[] = { 0, 2 };
static const int dl_quality_scales[] = { 8, 6, 4, 2, 1 };
static const int dl_thread_counts[] = { 0, 1, 2, 4, 8 };

extern void Cvar_SetDefault(const char *var_name);

static float DL_Clamp(float minv, float maxv, float v)
{
	if (v < minv)
		return minv;
	if (v > maxv)
		return maxv;
	return v;
}

static int DL_QualityFromScale(int scale)
{
	if (scale <= 1)
		return 4;
	if (scale <= 2)
		return 3;
	if (scale <= 4)
		return 2;
	if (scale <= 6)
		return 1;
	return 0;
}

static int DL_ThreadsIndex(int threads)
{
	int i;

	if (threads <= 0)
		return 0;
	for (i = 1; i < 5; i++) {
		if (threads <= dl_thread_counts[i])
			return i;
	}
	return 4;
}

static int DL_ModeIndex(int mode)
{
	if (mode >= 2)
		return 1;
	return 0;
}

static void DL_EnsureCvars(void)
{
	Cvar_Get("dl_enable", "1", CVAR_ARCHIVE);
	Cvar_Get("dl_mode", "0", CVAR_ARCHIVE);
	Cvar_Get("dl_scale", "4", CVAR_ARCHIVE);
	Cvar_Get("dl_lightscale", "1.35", CVAR_ARCHIVE);
	Cvar_Get("dl_skylight", "2.4", CVAR_ARCHIVE);
	Cvar_Get("dl_reflect", "0", CVAR_ARCHIVE);
	Cvar_Get("dl_entity_light", "1", CVAR_ARCHIVE);
	Cvar_Get("dl_weapon_light", "1", CVAR_ARCHIVE);
	Cvar_Get("dl_entity_shadows", "1", CVAR_ARCHIVE);
	Cvar_Get("dl_threads", "0", CVAR_ARCHIVE);
	Cvar_Get("dl_gpu", "1", CVAR_ARCHIVE);
	Cvar_Get("dl_spp", "1", CVAR_ARCHIVE);
	Cvar_Get("dl_bounces", "0", CVAR_ARCHIVE);
	Cvar_Get("dl_accum", "1", CVAR_ARCHIVE);
}

static void DL_SetMenuItemValues(void)
{
	int scale, threads, mode;

	DL_EnsureCvars();

	s_dl_enable_box.curvalue = Cvar_VariableIntValue("dl_enable") != 0;
	mode = Cvar_VariableIntValue("dl_mode");
	s_dl_mode_box.curvalue = DL_ModeIndex(mode);
	scale = Cvar_VariableIntValue("dl_scale");
	s_dl_quality_box.curvalue = DL_QualityFromScale(scale);
	s_dl_lightscale_slider.curvalue = DL_Clamp(5, 30, Cvar_VariableValue("dl_lightscale") * 10.0f);
	s_dl_skylight_slider.curvalue = DL_Clamp(0, 50, Cvar_VariableValue("dl_skylight") * 10.0f);
	s_dl_reflect_slider.curvalue = DL_Clamp(0, 10, Cvar_VariableValue("dl_reflect") * 10.0f);
	s_dl_entity_light_box.curvalue = Cvar_VariableIntValue("dl_entity_light") != 0;
	s_dl_weapon_light_box.curvalue = Cvar_VariableIntValue("dl_weapon_light") != 0;
	s_dl_entity_shadows_box.curvalue = Cvar_VariableIntValue("dl_entity_shadows") != 0;
	threads = Cvar_VariableIntValue("dl_threads");
	s_dl_threads_box.curvalue = DL_ThreadsIndex(threads);
	s_dl_gpu_box.curvalue = Cvar_VariableIntValue("dl_gpu") != 0;
}

static void DL_EnableFunc(void *unused)
{
	Cvar_SetValue("dl_enable", (float)s_dl_enable_box.curvalue);
}

static void DL_ModeFunc(void *unused)
{
	int i = s_dl_mode_box.curvalue;
	if (i < 0) i = 0;
	if (i > 1) i = 1;
	Cvar_SetValue("dl_mode", (float)dl_mode_cvals[i]);
	/* Path mode: prefer readable internal res on M1 */
	if (dl_mode_cvals[i] >= 2 && Cvar_VariableIntValue("dl_scale") >= 6)
		Cvar_SetValue("dl_scale", 4);
}

static void DL_QualityFunc(void *unused)
{
	int q = s_dl_quality_box.curvalue;
	if (q < 0) q = 0;
	if (q > 4) q = 4;
	Cvar_SetValue("dl_scale", (float)dl_quality_scales[q]);
}

static void DL_LightscaleFunc(void *unused)
{
	Cvar_SetValue("dl_lightscale", s_dl_lightscale_slider.curvalue / 10.0f);
}

static void DL_SkylightFunc(void *unused)
{
	Cvar_SetValue("dl_skylight", s_dl_skylight_slider.curvalue / 10.0f);
}

static void DL_ReflectFunc(void *unused)
{
	Cvar_SetValue("dl_reflect", s_dl_reflect_slider.curvalue / 10.0f);
}

static void DL_EntityLightFunc(void *unused)
{
	Cvar_SetValue("dl_entity_light", (float)s_dl_entity_light_box.curvalue);
}

static void DL_WeaponLightFunc(void *unused)
{
	Cvar_SetValue("dl_weapon_light", (float)s_dl_weapon_light_box.curvalue);
}

static void DL_EntityShadowsFunc(void *unused)
{
	Cvar_SetValue("dl_entity_shadows", (float)s_dl_entity_shadows_box.curvalue);
}

static void DL_ThreadsFunc(void *unused)
{
	int i = s_dl_threads_box.curvalue;
	if (i < 0) i = 0;
	if (i > 4) i = 4;
	Cvar_SetValue("dl_threads", (float)dl_thread_counts[i]);
}

static void DL_GpuFunc(void *unused)
{
	Cvar_SetValue("dl_gpu", (float)s_dl_gpu_box.curvalue);
}

static void DL_DefaultsFunc(void *unused)
{
	Cvar_SetDefault("dl_enable");
	Cvar_SetDefault("dl_mode");
	Cvar_SetDefault("dl_scale");
	Cvar_SetDefault("dl_lightscale");
	Cvar_SetDefault("dl_skylight");
	Cvar_SetDefault("dl_reflect");
	Cvar_SetDefault("dl_entity_light");
	Cvar_SetDefault("dl_weapon_light");
	Cvar_SetDefault("dl_entity_shadows");
	Cvar_SetDefault("dl_threads");
	Cvar_SetDefault("dl_gpu");
	DL_SetMenuItemValues();
}

static void DL_MenuDraw(menuframework_s *self)
{
	M_Banner("m_banner_video");
	Menu_AdjustCursor(self, 1);
	Menu_Draw(self);
}

static void DL_MenuInit(void)
{
	static const char *yesno_names[] = { "no", "yes", 0 };
	static const char *mode_names[] = { "hybrid", "path trace", 0 };
	static const char *quality_names[] = { "fast", "low", "medium", "high", "ultra", 0 };
	static const char *thread_names[] = { "auto", "1", "2", "4", "8", 0 };
	int y;

	DL_EnsureCvars();

	memset(&s_dl_menu, 0, sizeof(s_dl_menu));
	s_dl_menu.x = viddef.width / 2;
	s_dl_menu.y = viddef.height / 2 - 110;
	s_dl_menu.nitems = 0;

	s_dl_enable_box.generic.type = MTYPE_SPINCONTROL;
	s_dl_enable_box.generic.x = 0;
	s_dl_enable_box.generic.y = y = 0;
	s_dl_enable_box.generic.name = "dynamic lighting";
	s_dl_enable_box.generic.callback = DL_EnableFunc;
	s_dl_enable_box.itemnames = yesno_names;
	s_dl_enable_box.generic.statusbar = "Master switch for hybrid SoftDlights / path trace";

	s_dl_mode_box.generic.type = MTYPE_SPINCONTROL;
	s_dl_mode_box.generic.x = 0;
	s_dl_mode_box.generic.y = y += 10;
	s_dl_mode_box.generic.name = "lighting";
	s_dl_mode_box.generic.callback = DL_ModeFunc;
	s_dl_mode_box.itemnames = mode_names;
	s_dl_mode_box.generic.statusbar = "hybrid=black world, fixtures, projectiles, sky rays as dlights; path=fullscreen raytrace";

	s_dl_quality_box.generic.type = MTYPE_SPINCONTROL;
	s_dl_quality_box.generic.x = 0;
	s_dl_quality_box.generic.y = y += 10;
	s_dl_quality_box.generic.name = "path quality";
	s_dl_quality_box.generic.callback = DL_QualityFunc;
	s_dl_quality_box.itemnames = quality_names;
	s_dl_quality_box.generic.statusbar = "Path-trace internal resolution (higher = sharper, slower)";

	s_dl_lightscale_slider.generic.type = MTYPE_SLIDER;
	s_dl_lightscale_slider.generic.x = 0;
	s_dl_lightscale_slider.generic.y = y += 20;
	s_dl_lightscale_slider.generic.name = "light scale";
	s_dl_lightscale_slider.generic.callback = DL_LightscaleFunc;
	s_dl_lightscale_slider.minvalue = 5;
	s_dl_lightscale_slider.maxvalue = 30;
	s_dl_lightscale_slider.generic.statusbar = "Path-trace exposure / SoftDlights intensity scale";

	s_dl_skylight_slider.generic.type = MTYPE_SLIDER;
	s_dl_skylight_slider.generic.x = 0;
	s_dl_skylight_slider.generic.y = y += 10;
	s_dl_skylight_slider.generic.name = "sky light";
	s_dl_skylight_slider.generic.callback = DL_SkylightFunc;
	s_dl_skylight_slider.minvalue = 0;
	s_dl_skylight_slider.maxvalue = 50;
	s_dl_skylight_slider.generic.statusbar = "Sky rays in hybrid and path trace; 0 disables hybrid sky pools";

	s_dl_reflect_slider.generic.type = MTYPE_SLIDER;
	s_dl_reflect_slider.generic.x = 0;
	s_dl_reflect_slider.generic.y = y += 10;
	s_dl_reflect_slider.generic.name = "reflections";
	s_dl_reflect_slider.generic.callback = DL_ReflectFunc;
	s_dl_reflect_slider.minvalue = 0;
	s_dl_reflect_slider.maxvalue = 10;
	s_dl_reflect_slider.generic.statusbar = "Hybrid reflection layer; 0 = off";

	s_dl_entity_light_box.generic.type = MTYPE_SPINCONTROL;
	s_dl_entity_light_box.generic.x = 0;
	s_dl_entity_light_box.generic.y = y += 20;
	s_dl_entity_light_box.generic.name = "entity lighting";
	s_dl_entity_light_box.generic.callback = DL_EntityLightFunc;
	s_dl_entity_light_box.itemnames = yesno_names;
	s_dl_entity_light_box.generic.statusbar = "Enemies and items match SoftDlights floor luxels";

	s_dl_weapon_light_box.generic.type = MTYPE_SPINCONTROL;
	s_dl_weapon_light_box.generic.x = 0;
	s_dl_weapon_light_box.generic.y = y += 10;
	s_dl_weapon_light_box.generic.name = "weapon lighting";
	s_dl_weapon_light_box.generic.callback = DL_WeaponLightFunc;
	s_dl_weapon_light_box.itemnames = yesno_names;
	s_dl_weapon_light_box.generic.statusbar = "View weapon uses SoftDlights floor luxels";

	s_dl_entity_shadows_box.generic.type = MTYPE_SPINCONTROL;
	s_dl_entity_shadows_box.generic.x = 0;
	s_dl_entity_shadows_box.generic.y = y += 10;
	s_dl_entity_shadows_box.generic.name = "entity shadows";
	s_dl_entity_shadows_box.generic.callback = DL_EntityShadowsFunc;
	s_dl_entity_shadows_box.itemnames = yesno_names;
	s_dl_entity_shadows_box.generic.statusbar = "Player/enemies/items carve SoftDlights shadows";

	s_dl_gpu_box.generic.type = MTYPE_SPINCONTROL;
	s_dl_gpu_box.generic.x = 0;
	s_dl_gpu_box.generic.y = y += 20;
	s_dl_gpu_box.generic.name = "metal gpu";
	s_dl_gpu_box.generic.callback = DL_GpuFunc;
	s_dl_gpu_box.itemnames = yesno_names;
	s_dl_gpu_box.generic.statusbar = "Use Apple Silicon Metal for path trace / BVH";

	s_dl_threads_box.generic.type = MTYPE_SPINCONTROL;
	s_dl_threads_box.generic.x = 0;
	s_dl_threads_box.generic.y = y += 10;
	s_dl_threads_box.generic.name = "cpu threads";
	s_dl_threads_box.generic.callback = DL_ThreadsFunc;
	s_dl_threads_box.itemnames = thread_names;
	s_dl_threads_box.generic.statusbar = "CPU path-trace workers when Metal is off; auto uses cores";

	s_dl_defaults_action.generic.type = MTYPE_ACTION;
	s_dl_defaults_action.generic.x = 0;
	s_dl_defaults_action.generic.y = y += 20;
	s_dl_defaults_action.generic.name = "reset defaults";
	s_dl_defaults_action.generic.callback = DL_DefaultsFunc;
	s_dl_defaults_action.generic.statusbar = "Restore default dynamic lighting settings";

	DL_SetMenuItemValues();

	s_dl_menu.draw = DL_MenuDraw;
	s_dl_menu.key = NULL;

	Menu_AddItem(&s_dl_menu, (void *)&s_dl_enable_box);
	Menu_AddItem(&s_dl_menu, (void *)&s_dl_mode_box);
	Menu_AddItem(&s_dl_menu, (void *)&s_dl_quality_box);
	Menu_AddItem(&s_dl_menu, (void *)&s_dl_lightscale_slider);
	Menu_AddItem(&s_dl_menu, (void *)&s_dl_skylight_slider);
	Menu_AddItem(&s_dl_menu, (void *)&s_dl_reflect_slider);
	Menu_AddItem(&s_dl_menu, (void *)&s_dl_entity_light_box);
	Menu_AddItem(&s_dl_menu, (void *)&s_dl_weapon_light_box);
	Menu_AddItem(&s_dl_menu, (void *)&s_dl_entity_shadows_box);
	Menu_AddItem(&s_dl_menu, (void *)&s_dl_gpu_box);
	Menu_AddItem(&s_dl_menu, (void *)&s_dl_threads_box);
	Menu_AddItem(&s_dl_menu, (void *)&s_dl_defaults_action);
}

void M_Menu_DynLight_f(void)
{
	DL_MenuInit();
	M_PushMenu(&s_dl_menu);
}
