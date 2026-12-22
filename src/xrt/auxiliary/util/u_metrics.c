// Copyright 2022, Collabora, Ltd.
// SPDX-License-Identifier: BSL-1.0
/*!
 * @file
 * @brief  Metrics saving functions.
 * @author Jakob Bornecrantz <jakob@collabora.com>
 * @ingroup aux_util
 */

#include "os/os_threading.h"

#include "util/u_metrics.h"
#include "util/u_debug.h"

#include "monado_metrics.pb.h"
#include "pb_encode.h"

#include <stdio.h>
#include <stdint.h>

#define VERSION_MAJOR 1
#define VERSION_MINOR 1

static FILE *g_file = NULL;
static struct os_mutex g_file_mutex;
static bool g_metrics_initialized = false;
static bool g_metrics_early_flush = false;
static size_t g_bytes = 0;
static size_t g_max_bytes = 0;

DEBUG_GET_ONCE_OPTION(metrics_file, "XRT_METRICS_FILE", NULL)
DEBUG_GET_ONCE_BOOL_OPTION(metrics_early_flush, "XRT_METRICS_EARLY_FLUSH", false)
// Keeps a long recording bounded: at this size the file is renamed to "<file>.old"
// (replacing the previous one) and a new one is started. 0 means no limit.
DEBUG_GET_ONCE_NUM_OPTION(metrics_max_mb, "XRT_METRICS_MAX_MB", 0)



/*
 *
 * Helper functions.
 *
 */

static void
write_version_locked(void)
{
	monado_metrics_Record record = monado_metrics_Record_init_default;
	record.which_record = monado_metrics_Record_version_tag;
	record.record.version.major = VERSION_MAJOR;
	record.record.version.minor = VERSION_MINOR;

	uint8_t buffer[monado_metrics_Record_size + 10];
	pb_ostream_t stream = pb_ostream_from_buffer(buffer, sizeof(buffer));
	if (pb_encode_submessage(&stream, &monado_metrics_Record_msg, &record)) {
		fwrite(buffer, stream.bytes_written, 1, g_file);
		g_bytes += stream.bytes_written;
	}
}

// Called with the mutex held.
static void
rotate_locked(void)
{
	const char *path = debug_get_option_metrics_file();
	char old[4096];
	snprintf(old, sizeof(old), "%s.old", path);

	fclose(g_file);
	rename(path, old);
	g_file = fopen(path, "wb");
	g_bytes = 0;
	if (g_file == NULL) {
		U_LOG_E("Could not reopen metrics file '%s', recording stops.", path);
		return;
	}
	write_version_locked();
}

static void
write_record(monado_metrics_Record *r)
{
	uint8_t buffer[monado_metrics_Record_size + 10]; // Including submessage


	pb_ostream_t stream = pb_ostream_from_buffer(buffer, sizeof(buffer));
	bool ret = pb_encode_submessage(&stream, &monado_metrics_Record_msg, r);
	if (!ret) {
		U_LOG_E("Failed to encode metrics message!");
		return;
	}

	os_mutex_lock(&g_file_mutex);

	if (g_file == NULL) {
		os_mutex_unlock(&g_file_mutex);
		return;
	}

	fwrite(buffer, stream.bytes_written, 1, g_file);
	g_bytes += stream.bytes_written;
	if (g_max_bytes != 0 && g_bytes >= g_max_bytes) {
		rotate_locked();
	}

	if (g_metrics_early_flush && g_file != NULL) {
		fflush(g_file);
	}

	os_mutex_unlock(&g_file_mutex);
}

static void
write_version(uint32_t major, uint32_t minor)
{
	if (!g_metrics_initialized) {
		return;
	}

	monado_metrics_Record record = monado_metrics_Record_init_default;

	// Select which filed is used.
	record.which_record = monado_metrics_Record_version_tag;
	record.record.version.major = major;
	record.record.version.minor = minor;

	write_record(&record);
}


/*
 *
 * 'Exported' functions.
 *
 */

void
u_metrics_init(void)
{
	const char *str = debug_get_option_metrics_file();
	if (str == NULL) {
		U_LOG_D("No metrics file!");
		return;
	}

	g_file = fopen(str, "wb");
	if (g_file == NULL) {
		U_LOG_E("Could not open '%s'!", str);
		return;
	}

	os_mutex_init(&g_file_mutex);

	g_metrics_initialized = true;
	g_metrics_early_flush = debug_get_bool_option_metrics_early_flush();
	long max_mb = debug_get_num_option_metrics_max_mb();
	g_max_bytes = max_mb > 0 ? (size_t)max_mb * 1024 * 1024 : 0;
	g_bytes = 0;

	write_version(VERSION_MAJOR, VERSION_MINOR);

	U_LOG_I("Opened metrics file: '%s'", str);
}

void
u_metrics_close(void)
{
	if (!g_metrics_initialized) {
		return;
	}

	U_LOG_I("Closing metrics file: '%s'", debug_get_option_metrics_file());

	// At least try to avoid races.
	os_mutex_lock(&g_file_mutex);
	if (g_file != NULL) {
		fflush(g_file);
		fclose(g_file);
	}
	g_file = NULL;
	os_mutex_unlock(&g_file_mutex);

	os_mutex_destroy(&g_file_mutex);

	g_metrics_initialized = false;
}

bool
u_metrics_is_active(void)
{
	return g_metrics_initialized;
}

void
u_metrics_write_session_frame(struct u_metrics_session_frame *umsf)
{
	if (!g_metrics_initialized) {
		return;
	}

	monado_metrics_Record record = monado_metrics_Record_init_default;

	// Select which filed is used.
	record.which_record = monado_metrics_Record_session_frame_tag;

#define COPY(_0, _1, _2, _3, FIELD, _4) (record.record.session_frame.FIELD = umsf->FIELD);
	monado_metrics_SessionFrame_FIELDLIST(COPY, 0);
#undef COPY


	write_record(&record);
}

void
u_metrics_write_used(struct u_metrics_used *umu)
{
	if (!g_metrics_initialized) {
		return;
	}

	monado_metrics_Record record = monado_metrics_Record_init_default;

	// Select which filed is used.
	record.which_record = monado_metrics_Record_used_tag;

#define COPY(_0, _1, _2, _3, FIELD, _4) (record.record.used.FIELD = umu->FIELD);
	monado_metrics_Used_FIELDLIST(COPY, 0);
#undef COPY


	write_record(&record);
}

void
u_metrics_write_system_frame(struct u_metrics_system_frame *umsf)
{
	if (!g_metrics_initialized) {
		return;
	}

	monado_metrics_Record record = monado_metrics_Record_init_default;

	// Select which filed is used.
	record.which_record = monado_metrics_Record_system_frame_tag;

#define COPY(_0, _1, _2, _3, FIELD, _4) (record.record.system_frame.FIELD = umsf->FIELD);
	monado_metrics_SystemFrame_FIELDLIST(COPY, 0);
#undef COPY


	write_record(&record);
}

void
u_metrics_write_system_gpu_info(struct u_metrics_system_gpu_info *umgi)
{
	if (!g_metrics_initialized) {
		return;
	}

	monado_metrics_Record record = monado_metrics_Record_init_default;

	// Select which filed is used.
	record.which_record = monado_metrics_Record_system_gpu_info_tag;

#define COPY(_0, _1, _2, _3, FIELD, _4) (record.record.system_gpu_info.FIELD = umgi->FIELD);
	monado_metrics_SystemGpuInfo_FIELDLIST(COPY, 0);
#undef COPY


	write_record(&record);
}

void
u_metrics_write_system_present_info(struct u_metrics_system_present_info *umpi)
{
	if (!g_metrics_initialized) {
		return;
	}

	monado_metrics_Record record = monado_metrics_Record_init_default;

	// Select which filed is used.
	record.which_record = monado_metrics_Record_system_present_info_tag;

#define COPY(_0, _1, _2, _3, FIELD, _4) (record.record.system_present_info.FIELD = umpi->FIELD);
	monado_metrics_SystemPresentInfo_FIELDLIST(COPY, 0);
#undef COPY


	write_record(&record);
}
