// Copyright 2026, desu.
// SPDX-License-Identifier: BSL-1.0
/*!
 * @file
 * @brief  Devices seen in earlier runs, kept so they can be exposed before they are powered on.
 * @ingroup drv_steamvr_lh
 */

#pragma once

#include "xrt/xrt_defines.h"

#include <array>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

/*!
 * Everything a client can only learn when it connects. Clients take a snapshot of the device list, so
 * a device that is asleep has to look exactly like it will once the lighthouse driver activates it.
 */
struct RememberedDevice
{
	std::string serial;
	std::string profile;
	std::string manufacturer;
	std::string model;
	int32_t role{0};
	bool haptic{false};
	bool hand_tracking{false};
	std::array<std::optional<xrt_pose>, 2> palm_offsets{};
};

//! Reads the remembered devices, malformed lines are skipped.
std::vector<RememberedDevice>
remembered_devices_load(const std::string &path);

//! Replaces the file atomically.
bool
remembered_devices_save(const std::string &path, const std::vector<RememberedDevice> &devices);

/*!
 * Adds or updates a device. A left or right hand controller replaces any other one for that hand, so a
 * controller that is no longer used can't hold on to the hand role.
 *
 * @return true if the list changed.
 */
bool
remembered_devices_update(std::vector<RememberedDevice> &devices, const RememberedDevice &device);
