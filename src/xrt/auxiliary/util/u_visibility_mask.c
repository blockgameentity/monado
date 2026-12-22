// Copyright 2023, Collabora, Ltd.
// SPDX-License-Identifier: BSL-1.0
/*!
 * @file
 * @brief Visibility mask utilitary
 * @author Simon Zeni <simon.zeni@collabora.com>
 * @ingroup aux_util
 */

#include "math/m_mathinclude.h"

#include "u_misc.h"
#include "u_visibility_mask.h"
#include "u_logging.h"


#include <string.h>

static const struct xrt_vec2 vertices_hidden[] = {
    {1.0, 0.75},   {1.0, 1.0},   {0.75, 1.0},   {-1.0, 1.0},  {-1.0, 0.75}, {-0.75, 1.0},
    {-1.0, -0.75}, {-1.0, -1.0}, {-0.75, -1.0}, {0.75, -1.0}, {1.0, -1.0},  {1.0, -0.75},
};

static const uint32_t indices_hidden[] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11};

static const struct xrt_vec2 vertices_visible[] = {
    {1.f, -.75f}, {.75f, -1.f}, {-.75f, -1.f}, {-1.f, -.75f}, {-1.f, .75f},
    {-.75f, 1.f}, {.75f, 1.f},  {1.f, .75f},   {0.f, 0.f},
};

static const uint32_t indices_visible[] = {
    8, 2, 1, 3, 2, 8, 8, 1, 0, 6, 8, 7, 4, 8, 5, 8, 0, 7, 5, 8, 6, 4, 3, 8,
};

static const struct xrt_vec2 vertices_line[] = {
    {-.75f, -1.f}, {.75f, -1.f}, {1.f, -.75f}, {1.f, .75f}, {.75f, 1.f}, {-.75f, 1.f}, {-1.f, .75f}, {-1.f, -.75f},
};

static const uint32_t indices_line[] = {0, 1, 2, 3, 4, 5, 6, 7};

void
u_visibility_mask_get_default(enum xrt_visibility_mask_type type,
                              const struct xrt_fov *fov,
                              struct xrt_visibility_mask **out_mask)
{
	struct xrt_visibility_mask *mask = NULL;
	uint32_t nvertices = 0, nindices = 0;

	switch (type) {
	case XRT_VISIBILITY_MASK_TYPE_HIDDEN_TRIANGLE_MESH:
		nvertices = ARRAY_SIZE(vertices_hidden);
		nindices = ARRAY_SIZE(indices_hidden);
		break;
	case XRT_VISIBILITY_MASK_TYPE_VISIBLE_TRIANGLE_MESH:
		nvertices = ARRAY_SIZE(vertices_visible);
		nindices = ARRAY_SIZE(indices_visible);
		break;
	case XRT_VISIBILITY_MASK_TYPE_LINE_LOOP:
		nvertices = ARRAY_SIZE(vertices_line);
		nindices = ARRAY_SIZE(indices_line);
		break;
	}

	const size_t size =
	    sizeof(struct xrt_visibility_mask) + sizeof(uint32_t) * nindices + sizeof(struct xrt_vec2) * nvertices;
	mask = U_CALLOC_WITH_CAST(struct xrt_visibility_mask, size);
	if (mask == NULL) {
		U_LOG_E("failed to allocate out xrt_visibility_mask");
		goto out;
	}


	mask->type = type;
	mask->index_count = nindices;
	mask->vertex_count = nvertices;

	const struct xrt_vec2 *vertices = NULL;
	const uint32_t *indices = NULL;

	switch (type) {
	case XRT_VISIBILITY_MASK_TYPE_HIDDEN_TRIANGLE_MESH:
		vertices = vertices_hidden;
		indices = indices_hidden;
		break;
	case XRT_VISIBILITY_MASK_TYPE_VISIBLE_TRIANGLE_MESH:
		vertices = vertices_visible;
		indices = indices_visible;
		break;
	case XRT_VISIBILITY_MASK_TYPE_LINE_LOOP:
		vertices = vertices_line;
		indices = indices_line;
		break;
	}

	memcpy(xrt_visibility_mask_get_indices(mask), indices, sizeof(uint32_t) * nindices);


	const struct xrt_fov copy = *fov;

	const float tan_left = tanf(copy.angle_left);
	const float tan_right = tanf(copy.angle_right);

	const float tan_down = tanf(copy.angle_down);
	const float tan_up = tanf(copy.angle_up);

	const float tan_half_width = (tan_right - tan_left);
	const float tan_half_height = (tan_up - tan_down);

	const float tan_offset_x = ((tan_right + tan_left) - tan_half_width) / 2;
	const float tan_offset_y = tan_down;

	struct xrt_vec2 *dst = xrt_visibility_mask_get_vertices(mask);
	for (uint32_t i = 0; i < nvertices; i++) {
		struct xrt_vec2 v = vertices[i];

		// Yes this is really the simplest form, WolframAlpha agrees.
		v.x = (v.x * 0.5 + 0.5) * tan_half_width + tan_offset_x;
		v.y = (v.y * 0.5 + 0.5) * tan_half_height + tan_offset_y;

		dst[i] = v;
	}

out:
	*out_mask = mask; // Always NULL or allocated data.
}

/*
 *
 * Mask from an outline.
 *
 */

#define OUTLINE_MAX 128
#define BREAK_MAX (OUTLINE_MAX * 3 + 4)
#define TWO_PI (2.0 * M_PI)

struct vec2d
{
	double x, y;
};

static double
angle_of(double x, double y)
{
	double a = atan2(y, x);
	return a < 0 ? a + TWO_PI : a;
}

static int
compare_double(const void *a, const void *b)
{
	double d = *(const double *)a - *(const double *)b;
	return d < 0 ? -1 : (d > 0 ? 1 : 0);
}

//! Distance along the ray at @p angle to the rectangle around the origin.
static double
ray_rect(double angle, double left, double right, double down, double up)
{
	double dx = cos(angle);
	double dy = sin(angle);
	double r = INFINITY;
	if (dx > 1e-12) {
		r = fmin(r, right / dx);
	} else if (dx < -1e-12) {
		r = fmin(r, left / dx);
	}
	if (dy > 1e-12) {
		r = fmin(r, up / dy);
	} else if (dy < -1e-12) {
		r = fmin(r, down / dy);
	}
	return r;
}

//! Distance along the ray at @p angle to a counter-clockwise polygon that is star shaped around the origin.
static double
ray_outline(double angle, const struct vec2d *p, uint32_t count)
{
	double dx = cos(angle);
	double dy = sin(angle);
	for (uint32_t i = 0; i < count; i++) {
		struct vec2d a = p[i];
		struct vec2d b = p[(i + 1) % count];
		if (a.x * dy - a.y * dx < -1e-9 || dx * b.y - dy * b.x < -1e-9) {
			continue; // The ray passes outside this edge's wedge.
		}
		double ex = b.x - a.x;
		double ey = b.y - a.y;
		return (a.x * ey - a.y * ex) / (dx * ey - dy * ex);
	}
	return INFINITY;
}

bool
u_visibility_mask_from_outline(enum xrt_visibility_mask_type type,
                               const struct xrt_fov *fov,
                               const struct xrt_vec2 *outline,
                               uint32_t outline_count,
                               float margin_rad,
                               struct xrt_visibility_mask **out_mask)
{
	const double left = tan(fov->angle_left);
	const double right = tan(fov->angle_right);
	const double down = tan(fov->angle_down);
	const double up = tan(fov->angle_up);

	if (outline_count < 3 || outline_count > OUTLINE_MAX || !(left < 0 && right > 0 && down < 0 && up > 0)) {
		return false;
	}

	double area = 0;
	for (uint32_t i = 0; i < outline_count; i++) {
		struct xrt_vec2 a = outline[i];
		struct xrt_vec2 b = outline[(i + 1) % outline_count];
		area += (double)a.x * b.y - (double)a.y * b.x;
	}

	// Counter-clockwise, widened by the margin.
	struct vec2d p[OUTLINE_MAX];
	double turned = 0;
	for (uint32_t i = 0; i < outline_count; i++) {
		struct xrt_vec2 v = outline[area > 0 ? i : outline_count - 1 - i];
		double r = hypot(v.x, v.y);
		if (!(r > 1e-3) || !isfinite(r)) {
			return false;
		}
		double wide = tan(fmin(atan(r) + margin_rad, 1.55));
		p[i].x = v.x * wide / r;
		p[i].y = v.y * wide / r;
	}
	for (uint32_t i = 0; i < outline_count; i++) {
		struct vec2d a = p[i];
		struct vec2d b = p[(i + 1) % outline_count];
		double step = atan2(a.x * b.y - a.y * b.x, a.x * b.x + a.y * b.y);
		if (step < 0) {
			return false; // Not star shaped around the view axis.
		}
		turned += step;
	}
	if (fabs(turned - TWO_PI) > 1e-3) {
		return false;
	}

	/*
	 * The visible radius is min(outline, rectangle). Between these angles
	 * both are straight and one of them is the smaller, so the triangles
	 * below are exact.
	 */
	double angles[BREAK_MAX * 2];
	uint32_t n = 0;
	angles[n++] = angle_of(right, up);
	angles[n++] = angle_of(left, up);
	angles[n++] = angle_of(left, down);
	angles[n++] = angle_of(right, down);
	for (uint32_t i = 0; i < outline_count; i++) {
		struct vec2d a = p[i];
		struct vec2d b = p[(i + 1) % outline_count];
		angles[n++] = angle_of(a.x, a.y);

		// Where this edge crosses the rectangle.
		const double sides[4] = {left, right, down, up};
		for (int s = 0; s < 4; s++) {
			bool vertical = s < 2;
			double from = vertical ? a.x : a.y;
			double to = vertical ? b.x : b.y;
			if ((from - sides[s]) * (to - sides[s]) >= 0) {
				continue;
			}
			double t = (sides[s] - from) / (to - from);
			double x = a.x + t * (b.x - a.x);
			double y = a.y + t * (b.y - a.y);
			if (x >= left - 1e-9 && x <= right + 1e-9 && y >= down - 1e-9 && y <= up + 1e-9) {
				angles[n++] = angle_of(x, y);
			}
		}
	}
	qsort(angles, n, sizeof(angles[0]), compare_double);

	uint32_t count = 0;
	struct xrt_vec2 inner[BREAK_MAX * 2];
	struct xrt_vec2 outer[BREAK_MAX * 2];
	for (uint32_t i = 0; i < n; i++) {
		if (i > 0 && angles[i] - angles[i - 1] < 1e-5) {
			continue;
		}
		double rect = ray_rect(angles[i], left, right, down, up);
		double poly = ray_outline(angles[i], p, outline_count);
		if (!isfinite(poly)) {
			return false;
		}
		double r = fmin(rect, poly);
		inner[count] = (struct xrt_vec2){(float)(r * cos(angles[i])), (float)(r * sin(angles[i]))};
		outer[count] = (struct xrt_vec2){(float)(rect * cos(angles[i])), (float)(rect * sin(angles[i]))};
		count++;
	}

	uint32_t nvertices = 0;
	uint32_t nindices = 0;
	struct xrt_vec2 vertices[BREAK_MAX * 4];
	uint32_t indices[BREAK_MAX * 12];

	switch (type) {
	case XRT_VISIBILITY_MASK_TYPE_HIDDEN_TRIANGLE_MESH:
		for (uint32_t i = 0; i < count; i++) {
			vertices[nvertices++] = inner[i];
			vertices[nvertices++] = outer[i];
		}
		for (uint32_t i = 0; i < count; i++) {
			uint32_t j = (i + 1) % count;
			// Outline and rectangle meet: nothing hidden there, or only one triangle.
			bool open_i = hypotf(outer[i].x - inner[i].x, outer[i].y - inner[i].y) > 1e-5f;
			bool open_j = hypotf(outer[j].x - inner[j].x, outer[j].y - inner[j].y) > 1e-5f;
			if (open_i) {
				indices[nindices++] = i * 2;
				indices[nindices++] = i * 2 + 1;
				indices[nindices++] = j * 2 + (open_j ? 1 : 0);
			}
			if (open_j) {
				indices[nindices++] = i * 2;
				indices[nindices++] = j * 2 + 1;
				indices[nindices++] = j * 2;
			}
		}
		break;
	case XRT_VISIBILITY_MASK_TYPE_VISIBLE_TRIANGLE_MESH:
		for (uint32_t i = 0; i < count; i++) {
			vertices[nvertices++] = inner[i];
			indices[nindices++] = count;
			indices[nindices++] = i;
			indices[nindices++] = (i + 1) % count;
		}
		vertices[nvertices++] = (struct xrt_vec2){0, 0};
		break;
	case XRT_VISIBILITY_MASK_TYPE_LINE_LOOP:
		for (uint32_t i = 0; i < count; i++) {
			vertices[nvertices++] = inner[i];
			indices[nindices++] = i;
		}
		break;
	default: return false;
	}

	const size_t size =
	    sizeof(struct xrt_visibility_mask) + sizeof(uint32_t) * nindices + sizeof(struct xrt_vec2) * nvertices;
	struct xrt_visibility_mask *mask = U_CALLOC_WITH_CAST(struct xrt_visibility_mask, size);
	if (mask == NULL) {
		return false;
	}
	mask->type = type;
	mask->index_count = nindices;
	mask->vertex_count = nvertices;
	memcpy(xrt_visibility_mask_get_indices(mask), indices, sizeof(uint32_t) * nindices);
	memcpy(xrt_visibility_mask_get_vertices(mask), vertices, sizeof(struct xrt_vec2) * nvertices);
	*out_mask = mask;
	return true;
}

void
u_visibility_mask_get_noop(enum xrt_visibility_mask_type type, struct xrt_visibility_mask **out_mask)
{
	struct xrt_visibility_mask *mask = U_TYPED_CALLOC(struct xrt_visibility_mask);
	if (mask == NULL) {
		U_LOG_E("failed to allocate out xrt_visibility_mask");
		*out_mask = NULL;
		return;
	}

	mask->type = type;
	mask->index_count = 0;
	mask->vertex_count = 0;

	*out_mask = mask;
}
