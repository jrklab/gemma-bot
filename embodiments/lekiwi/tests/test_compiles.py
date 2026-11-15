# Copyright 2025 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Every LeKiwi source file and script compiles: most scripts aren't imported by any test (running
one would drive the robot), so a syntax error there would otherwise show only on the robot."""

import py_compile
from pathlib import Path

import pytest

LEKIWI = Path(__file__).resolve().parents[1]
FILES = sorted(p for p in LEKIWI.rglob("*.py") if ".venv" not in p.parts)


@pytest.mark.parametrize("path", FILES, ids=[str(p.relative_to(LEKIWI)) for p in FILES])
def test_compiles(path):
    py_compile.compile(str(path), doraise=True)
