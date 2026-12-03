# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""medgemma_edge: an on-device reference agent built on LiteRT-LM.

Read ``config.py`` (model + env vars), ``model.py`` (engine), ``agent.py`` (prompt, tools,
``Chat``), ``documents.py`` (card/slip JSON extraction), ``mdt.py`` (Medical Data Toolkit
document -> FHIR R4 Bundle), and ``tools/`` in that order.
"""
