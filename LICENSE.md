StudioRecon License
===================

Copyright (c) 2026 Minhyuk Hwang, Sangmin Kim, Seunguk Do, Daneul Kim, and
Jaesik Park (Seoul National University). All rights reserved.

This license covers the StudioRecon source code in this repository, released as
research material accompanying the paper *4D Human-Scene Reconstruction from
Low-Overlap Captures* (SIGGRAPH Conference Papers '26).


Grant
-----

Permission is granted, free of charge, to any person obtaining a copy of this
software and associated documentation (the *Software*), to use, copy, modify,
and merge the Software, and to publish results obtained with it, subject to the
conditions below.

The Software is provided for **non-commercial research and evaluation purposes
only**. Any commercial use, including but not limited to use in a product or
service, use to provide services to third parties, or internal use in support of
commercial activity, requires separate written permission from the copyright
holders.


Conditions
----------

1. The above copyright notice, this permission notice, and the attribution
   requirement below must be included in all copies or substantial portions of
   the Software.

2. Publications and public presentations of work that uses the Software must
   cite the accompanying paper.

3. Redistribution of modified versions must clearly identify them as modified
   and must not imply endorsement by the authors.


Third-Party Components
----------------------

This repository incorporates and depends on third-party research software whose
licenses continue to apply and, where more restrictive, take precedence over
this license.

In particular, parts of the Gaussian scene representation, renderer, and data
loaders in `studiorecon/` derive from the 3D Gaussian Splatting implementation
by Inria and the Max Planck Institut für Informatik, which is licensed for
research and evaluation use only. A copy of that license is provided at
`licenses/GAUSSIAN-SPLATTING-LICENSE.md`, and the affected files retain their
original copyright headers. The non-commercial restriction above is required by,
and consistent with, those upstream terms.

Components fetched into `third_party/`, the SMPL body model, model checkpoints,
and all datasets are governed solely by their own licenses and are not
redistributed by this repository. See `docs/THIRD_PARTY.md`,
`docs/CHECKPOINTS.md`, and `docs/DATASETS.md`.


Disclaimer
----------

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS
FOR A PARTICULAR PURPOSE, AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR
COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES, OR OTHER LIABILITY, WHETHER
IN AN ACTION OF CONTRACT, TORT, OR OTHERWISE, ARISING FROM, OUT OF, OR IN
CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
