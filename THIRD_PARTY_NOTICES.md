# Third-party notices

This file records the third-party material DentalSurfaceKit converts, credits, depends on or derives images from. It does not change the license of DentalSurfaceKit's own code and documentation, which is the PolyForm Noncommercial License 1.0.0 in [LICENSE](LICENSE). It is not legal advice.

## DentalSegmentator model

DentalSurfaceKit runs a Core ML adaptation of DentalSegmentator by Gauthier Dot and the DentalSegmentator contributors. The model is **not included** in this repository: you make your own copy with [Tools/ModelConversion](Tools/ModelConversion) from the published checkpoint.

- Original work: *DentalSegmentator nnU-Net pretrained model for CBCT image segmentation* (Dataset112 v100), published 18 March 2024, [Zenodo record 10829675](https://zenodo.org/records/10829675).
- Checkpoint: Dataset112, fold 0, `checkpoint_final.pth`; archive SHA-256 `bc5510cc93bc2100ab1faccb63512e09c1ca326c738b0a9939c074d82b38a4ac`, checkpoint SHA-256 `a3a91ae0f8d7ab403d8662e47d2f0bdf7fc51e7783b46632841274dff8266c32`.
- License: [Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/), for the original model and for any converted copy. The attribution, the list of changes and the full license text are in [MODEL_LICENSE](MODEL_LICENSE).
- Changes: conversion to a fixed-shape Core ML graph with rewritten instance normalization, mixed precision and raw-logit output; native resampling, normalization, Gaussian-weighted tile blending, label mapping, derived canal laterality, disconnected-island cleanup and surface reconstruction in Swift. These are changes made by the Dental CBCT Studio project, not an upstream release.
- The [Slicer extension](https://github.com/gaudot/SlicerDentalSegmentator) is a separate project under Apache-2.0 (Copyright (c) 2024, Gauthier DOT); its code is not used here, and its license does not relicense the model weights.

CC BY 4.0 permits redistribution and adaptation of the model, including commercial use, with attribution, a link to the license and an indication of changes. The model comes without warranties, including accuracy or fitness for a particular purpose. No DentalSurfaceKit license provision is intended to restrict the rights CC BY 4.0 grants in the model. The original authors do not endorse or certify DentalSurfaceKit.

## nnU-Net

The model was trained with nnU-Net, and the Core ML graph is rebuilt from nnU-Net architecture metadata. DentalSurfaceKit does not include nnU-Net code. Its tile blending, in `Sources/DentalSurfaceKit/Segmentation/DentalLogitsBlender.swift`, re-implements in Swift nnU-Net v2's sliding-window Gaussian blending method (`predict_sliding_window_return_logits` and `compute_gaussian`), with the same Gaussian parameters.

- Project: nnU-Net, by Fabian Isensee, Paul F. Jaeger, Simon A. A. Kohl, Jens Petersen and Klaus H. Maier-Hein
- Source: <https://github.com/MIC-DKFZ/nnUNet>
- License: Apache License 2.0 (full text below)
- Citation: Isensee F, Jaeger PF, Kohl SAA, Petersen J, Maier-Hein KH. *nnU-Net: a self-configuring method for deep learning-based biomedical image segmentation*. Nature Methods. 2021;18:203–211. <https://doi.org/10.1038/s41592-020-01008-z>

## VTK

The Smooth surface style uses a Swift port of the windowed-sinc smoothing filter in VTK's `vtkWindowedSincPolyDataFilter`, in `Sources/DentalSurfaceKit/Surfaces/SurfaceSmoother.swift`. The port includes VTK's search for the filter coefficients, kept step for step (Chebyshev coefficients of a Nuttall-windowed low-pass filter, with Newton steps on the cutoff offset), the filter passes over the mesh, and the centring and scaling of coordinates to the bounding box (VTK's `NormalizeCoordinates`). It uses the settings 3D Slicer chooses when it turns a label map into a closed surface. One deliberate change: fixed vertices keep their exact input position instead of being scaled by the filter's gain. No other VTK code is included, and VTK is not needed to build or run DentalSurfaceKit.

- Project: VTK, the Visualization Toolkit, by Ken Martin, Will Schroeder and Bill Lorensen, maintained by Kitware
- Source: <https://gitlab.kitware.com/vtk/vtk>
- License: BSD-3-Clause (VTK's copyright notice, conditions and disclaimer are reproduced in full below, as the license requires)

## dynamic-network-architectures

The model converter uses `dynamic-network-architectures` to instantiate the PlainConvUNet described by the checkpoint metadata. You install it with the converter's requirements; it is not included in this repository. The resulting Core ML graph contains the converted network operations and parameters.

- Maintainer: Division of Medical Image Computing, German Cancer Research Center (MIC-DKFZ)
- Source: <https://github.com/MIC-DKFZ/dynamic-network-architectures>
- License: Apache License 2.0 (full text below)

## Other converter dependencies

The converter's other pinned packages are installed by you from their own distributions and are not included here: Core ML Tools 8.3.0 (BSD-3-Clause), PyTorch 2.2.2 (BSD-style), NumPy 1.26.4 (BSD-3-Clause), SimpleITK 2.5.6 (Apache-2.0; only for the optional DICOM check) and setuptools 80.10.2 (MIT). Each is governed by its own license.

## README images

The three images in `docs/images` were made by running DentalSurfaceKit on case 280 of:

- Li, Xiang (2024). *3D multimodal dental dataset based on CBCT and oral scan*. figshare. Dataset. <https://doi.org/10.6084/m9.figshare.26965903.v3>
- License: [Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/)
- Changes: the published CBCT (NIfTI) was converted to a DICOM series, segmented with DentalSegmentator, turned into surfaces and rendered. No scan data or surface files are included in this repository.
- The images are shared under CC BY 4.0. The dataset's author does not endorse DentalSurfaceKit.

## Scientific citations requested by upstream

- Dot G, et al. DentalSegmentator: robust open source deep learning-based CT and CBCT image segmentation. *Journal of Dentistry*. 2024;147:105130. <https://doi.org/10.1016/j.jdent.2024.105130>
- Isensee F, et al. *nnU-Net: a self-configuring method for deep learning-based biomedical image segmentation*. Nature Methods. 2021;18:203–211. [doi:10.1038/s41592-020-01008-z](https://doi.org/10.1038/s41592-020-01008-z).

Scientific citation does not transfer responsibility for DentalSurfaceKit or establish clinical validation.

## Apache License 2.0

```text
                                 Apache License
                           Version 2.0, January 2004
                        http://www.apache.org/licenses/

   TERMS AND CONDITIONS FOR USE, REPRODUCTION, AND DISTRIBUTION

   1. Definitions.

      "License" shall mean the terms and conditions for use, reproduction,
      and distribution as defined by Sections 1 through 9 of this document.

      "Licensor" shall mean the copyright owner or entity authorized by
      the copyright owner that is granting the License.

      "Legal Entity" shall mean the union of the acting entity and all
      other entities that control, are controlled by, or are under common
      control with that entity. For the purposes of this definition,
      "control" means (i) the power, direct or indirect, to cause the
      direction or management of such entity, whether by contract or
      otherwise, or (ii) ownership of fifty percent (50%) or more of the
      outstanding shares, or (iii) beneficial ownership of such entity.

      "You" (or "Your") shall mean an individual or Legal Entity
      exercising permissions granted by this License.

      "Source" form shall mean the preferred form for making modifications,
      including but not limited to software source code, documentation
      source, and configuration files.

      "Object" form shall mean any form resulting from mechanical
      transformation or translation of a Source form, including but
      not limited to compiled object code, generated documentation,
      and conversions to other media types.

      "Work" shall mean the work of authorship, whether in Source or
      Object form, made available under the License, as indicated by a
      copyright notice that is included in or attached to the work
      (an example is provided in the Appendix below).

      "Derivative Works" shall mean any work, whether in Source or Object
      form, that is based on (or derived from) the Work and for which the
      editorial revisions, annotations, elaborations, or other modifications
      represent, as a whole, an original work of authorship. For the purposes
      of this License, Derivative Works shall not include works that remain
      separable from, or merely link (or bind by name) to the interfaces of,
      the Work and Derivative Works thereof.

      "Contribution" shall mean any work of authorship, including
      the original version of the Work and any modifications or additions
      to that Work or Derivative Works thereof, that is intentionally
      submitted to Licensor for inclusion in the Work by the copyright owner
      or by an individual or Legal Entity authorized to submit on behalf of
      the copyright owner. For the purposes of this definition, "submitted"
      means any form of electronic, verbal, or written communication sent
      to the Licensor or its representatives, including but not limited to
      communication on electronic mailing lists, source code control systems,
      and issue tracking systems that are managed by, or on behalf of, the
      Licensor for the purpose of discussing and improving the Work, but
      excluding communication that is conspicuously marked or otherwise
      designated in writing by the copyright owner as "Not a Contribution."

      "Contributor" shall mean Licensor and any individual or Legal Entity
      on behalf of whom a Contribution has been received by Licensor and
      subsequently incorporated within the Work.

   2. Grant of Copyright License. Subject to the terms and conditions of
      this License, each Contributor hereby grants to You a perpetual,
      worldwide, non-exclusive, no-charge, royalty-free, irrevocable
      copyright license to reproduce, prepare Derivative Works of,
      publicly display, publicly perform, sublicense, and distribute the
      Work and such Derivative Works in Source or Object form.

   3. Grant of Patent License. Subject to the terms and conditions of
      this License, each Contributor hereby grants to You a perpetual,
      worldwide, non-exclusive, no-charge, royalty-free, irrevocable
      (except as stated in this section) patent license to make, have made,
      use, offer to sell, sell, import, and otherwise transfer the Work,
      where such license applies only to those patent claims licensable
      by such Contributor that are necessarily infringed by their
      Contribution(s) alone or by combination of their Contribution(s)
      with the Work to which such Contribution(s) was submitted. If You
      institute patent litigation against any entity (including a
      cross-claim or counterclaim in a lawsuit) alleging that the Work
      or a Contribution incorporated within the Work constitutes direct
      or contributory patent infringement, then any patent licenses
      granted to You under this License for that Work shall terminate
      as of the date such litigation is filed.

   4. Redistribution. You may reproduce and distribute copies of the
      Work or Derivative Works thereof in any medium, with or without
      modifications, and in Source or Object form, provided that You
      meet the following conditions:

      (a) You must give any other recipients of the Work or
          Derivative Works a copy of this License; and

      (b) You must cause any modified files to carry prominent notices
          stating that You changed the files; and

      (c) You must retain, in the Source form of any Derivative Works
          that You distribute, all copyright, patent, trademark, and
          attribution notices from the Source form of the Work,
          excluding those notices that do not pertain to any part of
          the Derivative Works; and

      (d) If the Work includes a "NOTICE" text file as part of its
          distribution, then any Derivative Works that You distribute must
          include a readable copy of the attribution notices contained
          within such NOTICE file, excluding those notices that do not
          pertain to any part of the Derivative Works, in at least one
          of the following places: within a NOTICE text file distributed
          as part of the Derivative Works; within the Source form or
          documentation, if provided along with the Derivative Works; or,
          within a display generated by the Derivative Works, if and
          wherever such third-party notices normally appear. The contents
          of the NOTICE file are for informational purposes only and
          do not modify the License. You may add Your own attribution
          notices within Derivative Works that You distribute, alongside
          or as an addendum to the NOTICE text from the Work, provided
          that such additional attribution notices cannot be construed
          as modifying the License.

      You may add Your own copyright statement to Your modifications and
      may provide additional or different license terms and conditions
      for use, reproduction, or distribution of Your modifications, or
      for any such Derivative Works as a whole, provided Your use,
      reproduction, and distribution of the Work otherwise complies with
      the conditions stated in this License.

   5. Submission of Contributions. Unless You explicitly state otherwise,
      any Contribution intentionally submitted for inclusion in the Work
      by You to the Licensor shall be under the terms and conditions of
      this License, without any additional terms or conditions.
      Notwithstanding the above, nothing herein shall supersede or modify
      the terms of any separate license agreement you may have executed
      with Licensor regarding such Contributions.

   6. Trademarks. This License does not grant permission to use the trade
      names, trademarks, service marks, or product names of the Licensor,
      except as required for reasonable and customary use in describing the
      origin of the Work and reproducing the content of the NOTICE file.

   7. Disclaimer of Warranty. Unless required by applicable law or
      agreed to in writing, Licensor provides the Work (and each
      Contributor provides its Contributions) on an "AS IS" BASIS,
      WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or
      implied, including, without limitation, any warranties or conditions
      of TITLE, NON-INFRINGEMENT, MERCHANTABILITY, or FITNESS FOR A
      PARTICULAR PURPOSE. You are solely responsible for determining the
      appropriateness of using or redistributing the Work and assume any
      risks associated with Your exercise of permissions under this License.

   8. Limitation of Liability. In no event and under no legal theory,
      whether in tort (including negligence), contract, or otherwise,
      unless required by applicable law (such as deliberate and grossly
      negligent acts) or agreed to in writing, shall any Contributor be
      liable to You for damages, including any direct, indirect, special,
      incidental, or consequential damages of any character arising as a
      result of this License or out of the use or inability to use the
      Work (including but not limited to damages for loss of goodwill,
      work stoppage, computer failure or malfunction, or any and all
      other commercial damages or losses), even if such Contributor
      has been advised of the possibility of such damages.

   9. Accepting Warranty or Additional Liability. While redistributing
      the Work or Derivative Works thereof, You may choose to offer,
      and charge a fee for, acceptance of support, warranty, indemnity,
      or other liability obligations and/or rights consistent with this
      License. However, in accepting such obligations, You may act only
      on Your own behalf and on Your sole responsibility, not on behalf
      of any other Contributor, and only if You agree to indemnify,
      defend, and hold each Contributor harmless for any liability
      incurred by, or claims asserted against, such Contributor by reason
      of your accepting any such warranty or additional liability.

   END OF TERMS AND CONDITIONS

   APPENDIX: How to apply the Apache License to your work.

      To apply the Apache License to your work, attach the following
      boilerplate notice, with the fields enclosed by brackets "[]"
      replaced with your own identifying information. (Don't include
      the brackets!)  The text should be enclosed in the appropriate
      comment syntax for the file format. We also recommend that a
      file or class name and description of purpose be included on the
      same "printed page" as the copyright notice for easier
      identification within third-party archives.

   Copyright [yyyy] [name of copyright owner]

   Licensed under the Apache License, Version 2.0 (the "License");
   you may not use this file except in compliance with the License.
   You may obtain a copy of the License at

       http://www.apache.org/licenses/LICENSE-2.0

   Unless required by applicable law or agreed to in writing, software
   distributed under the License is distributed on an "AS IS" BASIS,
   WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
   See the License for the specific language governing permissions and
   limitations under the License.
```

## VTK license (BSD-3-Clause)

Reproduced exactly from VTK's `Copyright.txt` (<https://gitlab.kitware.com/vtk/vtk/-/raw/master/Copyright.txt>).

```text
/*=========================================================================

  Program:   Visualization Toolkit
  Module:    Copyright.txt

Copyright (c) 1993-2015 Ken Martin, Will Schroeder, Bill Lorensen
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

 * Redistributions of source code must retain the above copyright notice,
   this list of conditions and the following disclaimer.

 * Redistributions in binary form must reproduce the above copyright notice,
   this list of conditions and the following disclaimer in the documentation
   and/or other materials provided with the distribution.

 * Neither name of Ken Martin, Will Schroeder, or Bill Lorensen nor the names
   of any contributors may be used to endorse or promote products derived
   from this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS ``AS IS''
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
ARE DISCLAIMED. IN NO EVENT SHALL THE AUTHORS OR CONTRIBUTORS BE LIABLE FOR
ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

=========================================================================*/
```
