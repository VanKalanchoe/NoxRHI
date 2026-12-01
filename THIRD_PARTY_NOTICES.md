# Third-Party Notices — NoxRHI

NoxRHI itself is licensed under the **MIT License** (see [LICENSE](LICENSE)).  
This file lists the third-party libraries used by NoxRHI and their redistribution requirements.

---

### Slang Shader Compiler — Apache License 2.0 with LLVM Exception
Copyright (c) The Khronos Group Inc. / NVIDIA Corporation.  
https://shader-slang.org

### D3D12 Memory Allocator (D3D12MA) — MIT License
Copyright (c) 2019-2026 Advanced Micro Devices, Inc. All rights reserved.  
https://github.com/GPUOpen-LibrariesAndSDKs/D3D12MemoryAllocator

### VulkanMemoryAllocator-Hpp / VulkanMemoryAllocator (VMA) — CC0 1.0 / MIT License
Copyright (c) 2017-2026 Advanced Micro Devices, Inc. / VMA-Hpp contributors.  
https://github.com/YaaZ/VulkanMemoryAllocator-Hpp

### NVIDIA NRI / NRD — MIT License
Copyright (c) 2021 NVIDIA CORPORATION. All rights reserved.  
https://github.com/NVIDIA-RTX/NRI

### NVIDIA Streamline (optional) — MIT License (+ Bundled SDK Notices)
Copyright (c) 2023 NVIDIA CORPORATION. All rights reserved.  
https://github.com/NVIDIAGameWorks/Streamline

*Compliance note:* When shipping Streamline plugins (`sl.*.dll`), preserve the notices in `vendors/Streamline/3rd-party-licenses.md` and `vendors/Streamline/license.txt`. Do **not** ship `NVIDIA Nsight Perf SDK` binaries unless complying with its separate proprietary SDK license (`vendors/Streamline/NVIDIA Nsight Perf SDK License (28Sept2022).pdf`).

### Dear ImGui (examples only) — MIT License
Copyright (c) 2014-2026 Omar Cornut.  
https://github.com/ocornut/imgui

### SDL3 (examples only) — zlib License
Copyright (C) 1997-2026 Sam Lantinga <slouken@libsdl.org>.  
https://libsdl.org

### stb (examples only) — MIT License / Public Domain
Copyright (c) 2017 Sean Barrett.  
https://github.com/nothings/stb

---

## Standard License Texts

### MIT License (applies to D3D12MA, VMA, NVIDIA NRI/NRD, Streamline, Dear ImGui, stb)
Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.

### Apache License 2.0 (applies to Slang with LLVM Exception)
Licensed under the Apache License, Version 2.0 (the "License"); you may not use these files except in compliance with the License. You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0. Unless required by applicable law or agreed to in writing, software distributed under the License is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.

### zlib License (applies to SDL3)
This software is provided 'as-is', without any express or implied warranty. In no event will the authors be held liable for any damages arising from the use of this software. Permission is granted to anyone to use this software for any purpose, including commercial applications, and to alter it and redistribute it freely, subject to the following restrictions:

1. The origin of this software must not be misrepresented; you must not claim that you wrote the original software.
2. Altered source versions must be plainly marked as such, and must not be misrepresented as being the original software.
3. This notice may not be removed or altered from any source distribution.
