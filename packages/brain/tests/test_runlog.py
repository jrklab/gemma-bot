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

"""A run's folder is its own (common/runlog.py run_dir)."""

from gemma_bot.brain.common import runlog


def test_runs_started_in_the_same_second_get_folders_of_their_own(tmp_path, monkeypatch):
    # Nov 27: a desk pick and a sim trial started in the same second shared
    # runs/20261127T172726-skills-pick, their events in one log and their frames overwritten.
    monkeypatch.setattr(runlog.time, "strftime", lambda fmt: "20261127T172726")
    a, b, c = (runlog.run_dir(tmp_path / "runs", "skills-pick") for _ in range(3))
    assert [p.name for p in (a, b, c)] == ["20261127T172726-skills-pick", "20261127T172726-skills-pick-2",
                                           "20261127T172726-skills-pick-3"]
    assert all(p.is_dir() for p in (a, b, c))
