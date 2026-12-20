//
// Copyright (C) 2019-2022 Pablo Delgado Krämer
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

#include <stdint.h>
#include <string>
#include <memory>
#include <vector>
#include <unordered_map>

namespace gtl
{
  struct McMdlMaterial;

  enum class McOpacityClassification
  {
    Opaque,
    Cutout,
    Transparent
  };

  struct McImageMetadata
  {
    uint8_t usedChannels = 0xFF;
  };

  using McImageMetadataMap = std::unordered_map<std::string, McImageMetadata>;

  struct McMaterial
  {
    bool hasBackfaceBsdf;
    bool hasBackfaceEdf;
    bool hasVolumeAbsorptionCoeff;
    bool hasVolumeScatteringCoeff;
    McOpacityClassification opacityClass;
    bool isAnimated;
    bool isEmissive;
    bool isThinWalled;
    float directionalBias;
    std::string resourcePathPrefix;
    std::shared_ptr<McMdlMaterial> mdlMaterial;
    bool requiresSceneTransforms;
    std::vector<const char*> sceneDataNames;
    std::vector<McImageMetadata> imageMetadata;
  };
}
