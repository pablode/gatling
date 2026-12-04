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

#include <MaterialXCore/Document.h>

#ifdef OCIO
#include <OpenColorIO/OpenColorIO.h>
namespace ocio = OCIO_NAMESPACE;
#endif

#include <memory>

namespace gtl
{
  class McMtlxDocumentPatcher
  {
  public:
    McMtlxDocumentPatcher(const MaterialX::DocumentPtr mtlxStdLib, const std::string& customNodesPath);

    MaterialX::DocumentPtr patch(const MaterialX::DocumentPtr document, [[maybe_unused]] bool usdPreviewSurfacePresenceOverride) const;

  private:
    MaterialX::DocumentPtr m_stdlib;
    MaterialX::DocumentPtr m_stdlibUpsPresence;
#ifdef OCIO
    ocio::ConstConfigRcPtr m_ocioConfig;
#endif
  };
}
