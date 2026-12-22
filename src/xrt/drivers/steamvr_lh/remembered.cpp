// Copyright 2026, desu.
// SPDX-License-Identifier: BSL-1.0
/*!
 * @file
 * @brief  Devices seen in earlier runs, kept so they can be exposed before they are powered on.
 * @ingroup drv_steamvr_lh
 */

#include "remembered.hpp"

#include "openvr_driver.h"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <limits>
#include <locale>
#include <sstream>

namespace {

constexpr const char *HEADER = "monado-steamvr-lh-devices 1";
constexpr size_t FIELD_COUNT = 9;

// One device per line, tab separated.
std::string
clean(std::string s)
{
	std::erase_if(s, [](char c) { return c == '\0' || c == '\t' || c == '\n' || c == '\r'; });
	return s;
}

std::string
pose_to_string(const std::optional<xrt_pose> &pose)
{
	if (!pose) {
		return "-";
	}
	std::ostringstream ss;
	ss.imbue(std::locale::classic());
	ss.precision(std::numeric_limits<float>::max_digits10);
	const auto &q = pose->orientation;
	const auto &p = pose->position;
	ss << q.x << ' ' << q.y << ' ' << q.z << ' ' << q.w << ' ' << p.x << ' ' << p.y << ' ' << p.z;
	return ss.str();
}

bool
pose_from_string(const std::string &str, std::optional<xrt_pose> &out)
{
	out.reset();
	if (str == "-") {
		return true;
	}
	std::istringstream ss(str);
	ss.imbue(std::locale::classic());
	xrt_pose pose{};
	auto &q = pose.orientation;
	auto &p = pose.position;
	if (!(ss >> q.x >> q.y >> q.z >> q.w >> p.x >> p.y >> p.z)) {
		return false;
	}
	const float len = q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w;
	if (!std::isfinite(len) || std::fabs(len - 1.0f) > 0.05f) {
		return false;
	}
	out = pose;
	return true;
}

std::string
to_line(const RememberedDevice &d)
{
	std::ostringstream ss;
	ss.imbue(std::locale::classic());
	ss << clean(d.serial) << '\t' << clean(d.profile) << '\t' << clean(d.manufacturer) << '\t' << clean(d.model)
	   << '\t' << d.role << '\t' << (d.haptic ? 1 : 0) << '\t' << (d.hand_tracking ? 1 : 0) << '\t'
	   << pose_to_string(d.palm_offsets[0]) << '\t' << pose_to_string(d.palm_offsets[1]);
	return ss.str();
}

bool
from_line(const std::string &line, RememberedDevice &out)
{
	std::vector<std::string> fields;
	std::istringstream ss(line);
	for (std::string field; std::getline(ss, field, '\t');) {
		fields.push_back(field);
	}
	if (fields.size() != FIELD_COUNT || fields[0].empty() || fields[1].empty()) {
		return false;
	}

	out.serial = fields[0];
	out.profile = fields[1];
	out.manufacturer = fields[2];
	out.model = fields[3];

	std::istringstream role(fields[4]);
	if (!(role >> out.role)) {
		return false;
	}

	out.haptic = fields[5] == "1";
	out.hand_tracking = fields[6] == "1";
	return pose_from_string(fields[7], out.palm_offsets[0]) && pose_from_string(fields[8], out.palm_offsets[1]);
}

} // namespace

std::vector<RememberedDevice>
remembered_devices_load(const std::string &path)
{
	std::vector<RememberedDevice> devices;
	std::ifstream file(path);
	std::string line;
	if (!std::getline(file, line) || line != HEADER) {
		return devices;
	}
	while (std::getline(file, line)) {
		RememberedDevice device;
		if (from_line(line, device)) {
			remembered_devices_update(devices, device);
		}
	}
	return devices;
}

bool
remembered_devices_save(const std::string &path, const std::vector<RememberedDevice> &devices)
{
	std::error_code ec;
	std::filesystem::create_directories(std::filesystem::path(path).parent_path(), ec);

	const std::string tmp = path + ".tmp";
	{
		std::ofstream file(tmp, std::ios::trunc);
		file << HEADER << '\n';
		for (const auto &device : devices) {
			file << to_line(device) << '\n';
		}
		file.close();
		if (!file) {
			return false;
		}
	}
	std::filesystem::rename(tmp, path, ec);
	return !ec;
}

bool
remembered_devices_update(std::vector<RememberedDevice> &devices, const RememberedDevice &device)
{
	const std::string line = to_line(device);
	for (const auto &d : devices) {
		if (d.serial == device.serial && to_line(d) == line) {
			return false;
		}
	}

	const bool has_hand = device.role == vr::TrackedControllerRole_LeftHand || //
	                      device.role == vr::TrackedControllerRole_RightHand;
	std::erase_if(devices, [&](const RememberedDevice &d) {
		return d.serial == device.serial || (has_hand && d.role == device.role);
	});
	devices.push_back(device);
	return true;
}
