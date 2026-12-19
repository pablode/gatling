//
// Copyright (C) 2019 Pablo Delgado Krämer
//
// This program is free software: you can redistribute it and/or modify
// it under the terms of the GNU General Public License as published by
// the Free Software Foundation, either version 3 of the License, or
// (at your option) any later version.
//
// This program is distributed in the hope that it will be useful,
// but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
// GNU General Public License for more details.
//
// You should have received a copy of the GNU General Public License
// along with this program. If not, see <https://www.gnu.org/licenses/>.
//

#pragma once

#include <stddef.h>
#include <stdint.h>

#include <vector>

namespace gtl
{
  enum class ImgioColorSpace
  {
    Default,
    Linear,
    Srgb,
    Other
  };

  enum class ImgioFormat
  {
    Unsupported,
    Rgba8Unorm,
    Rgba16Float,
    R32Float,
    Bc1Unorm,
    Bc1UnormSrgb,
    Bc2Unorm,
    Bc2UnormSrgb,
    Bc3Unorm,
    Bc3UnormSrgb,
    Bc4Unorm,
    Bc4Snorm,
    Bc5Unorm,
    Bc5Snorm,
    Bc7Unorm,
    Bc7UnormSrgb
  };

  // For uncompressed formats, the format describes the component type; the number of
  // components per pixel is stored in ImgioImage::channelCount and ranges from 1 to 4.
  struct ImgioImage
  {
    ImgioFormat format = ImgioFormat::Rgba8Unorm;
    ImgioColorSpace colorSpace = ImgioColorSpace::Default;
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t channelCount = 4;
    size_t size = 0;
    std::vector<uint8_t> data;
  };
}
