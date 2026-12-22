// Copyright 2023, Collabora, Ltd.
// SPDX-License-Identifier: BSL-1.0
/*!
 * @file
 * @brief Visibility mask utilitary header
 * @author Simon Zeni <simon.zeni@collabora.com>
 * @ingroup aux_util
 */

#include "xrt/xrt_defines.h"
#include "xrt/xrt_visibility_mask.h"


#ifdef __cplusplus
extern "C" {
#endif


/*!
 * Default visibility mask, only returns a very simple mask with four small
 * triangles in each corner, scaled to the given FoV so it matches the OpenXR
 * conventions. The caller must take care of de-allocating the mask once done
 * with it.
 *
 * @ingroup aux_util
 */
void
u_visibility_mask_get_default(enum xrt_visibility_mask_type type,
                              const struct xrt_fov *fov,
                              struct xrt_visibility_mask **out_mask);

/*!
 * Visibility mask from the outline of the visible area, clipped to the given FoV.
 * The outline is in view space on the z=-1 plane (tangents, +y up), in either
 * winding, and every ray from the view axis must cross it once. It is first
 * widened by @p margin_rad as seen from the eye, for the compositor's
 * reprojection. Returns false and leaves @p out_mask alone if the outline can't
 * be used.
 *
 * @ingroup aux_util
 */
bool
u_visibility_mask_from_outline(enum xrt_visibility_mask_type type,
                               const struct xrt_fov *fov,
                               const struct xrt_vec2 *outline,
                               uint32_t outline_count,
                               float margin_rad,
                               struct xrt_visibility_mask **out_mask);

/*!
 * No-op visibility mask with zero vertices and indices. The caller must take
 * care of de-allocating the mask once done with it.
 *
 * @ingroup aux_util
 */
void
u_visibility_mask_get_noop(enum xrt_visibility_mask_type type, struct xrt_visibility_mask **out_mask);


#ifdef __cplusplus
}
#endif
