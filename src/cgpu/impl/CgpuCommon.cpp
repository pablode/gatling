//
// Copyright (C) 2026 Pablo Delgado Krämer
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

#include "Cgpu.h"

#include <gtl/gb/Log.h>

namespace gtl
{
  uint32_t cgpuGetImageFormatBpp(CgpuImageFormat format)
  {
    switch (format)
    {
    case CgpuImageFormat::R8Unorm:
      return 1;
    case CgpuImageFormat::R8G8Unorm:
      return 2;
    case CgpuImageFormat::R8G8B8A8Unorm:
    case CgpuImageFormat::R16G16Sfloat:
    case CgpuImageFormat::R32Sfloat:
      return 4;
    case CgpuImageFormat::R16G16B16A16Sfloat:
      return 8;
    case CgpuImageFormat::R32G32B32A32Sfloat:
      return 16;
    case CgpuImageFormat::Bc1Unorm:
    case CgpuImageFormat::Bc1UnormSrgb:
    case CgpuImageFormat::Bc4Unorm:
    case CgpuImageFormat::Bc4Snorm:
      return 8;
    case CgpuImageFormat::Bc2Unorm:
    case CgpuImageFormat::Bc2UnormSrgb:
    case CgpuImageFormat::Bc3Unorm:
    case CgpuImageFormat::Bc3UnormSrgb:
    case CgpuImageFormat::Bc5Unorm:
    case CgpuImageFormat::Bc5Snorm:
    case CgpuImageFormat::Bc7Unorm:
    case CgpuImageFormat::Bc7UnormSrgb:
      return 16;
    default:
      GB_FATAL("unhandled image format");
    }
  }

  uint32_t cgpuGetImageFormatBlockSize(CgpuImageFormat format)
  {
    switch (format)
    {
    case CgpuImageFormat::Bc1Unorm:
    case CgpuImageFormat::Bc1UnormSrgb:
    case CgpuImageFormat::Bc2Unorm:
    case CgpuImageFormat::Bc2UnormSrgb:
    case CgpuImageFormat::Bc3Unorm:
    case CgpuImageFormat::Bc3UnormSrgb:
    case CgpuImageFormat::Bc4Unorm:
    case CgpuImageFormat::Bc4Snorm:
    case CgpuImageFormat::Bc5Unorm:
    case CgpuImageFormat::Bc5Snorm:
    case CgpuImageFormat::Bc7Unorm:
    case CgpuImageFormat::Bc7UnormSrgb:
      return 4;
    default:
      return 1;
    }
  }
}
