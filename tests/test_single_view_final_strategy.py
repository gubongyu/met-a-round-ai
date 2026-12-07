"""FinalSingleViewStrategy 단위 테스트 + DI 조립 검증.

실제 추론(SingleViewFinalModel)은 GPU·가중치가 필요하므로 여기서는 로드 전 방어와
predict_batch 위임만 fake 모델로 검증한다. DI 는 layout_strategy 설정 분기를 확인한다.
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from app.core.exceptions import ModelInferenceError  # noqa: E402
from app.infrastructure.ai import FinalSingleViewStrategy  # noqa: E402


class TestFinalSingleViewStrategy:
    async def test_predict_without_load_raises(self):
        s = FinalSingleViewStrategy()
        with pytest.raises(ModelInferenceError):
            await s.predict(np.zeros((10, 10, 3), np.uint8))

    async def test_predict_batch_delegates(self):
        s = FinalSingleViewStrategy()

        class FakeModel:
            def predict_batch(self, images):
                return [{"vertices": [], "edges": []} for _ in images]

        s._model = FakeModel()
        out = await s.predict_batch([np.zeros((10, 10, 3), np.uint8)] * 2)
        assert len(out) == 2


def test_di_builds_single_view_final(monkeypatch):
    from app.core import dependencies as deps
    from app.core.config import get_settings

    monkeypatch.setattr(get_settings(), "layout_strategy", "single_view_final")
    s = deps._build_layout_strategy()
    assert type(s).__name__ == "FinalSingleViewStrategy"
