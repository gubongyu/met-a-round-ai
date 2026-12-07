"""벤더링된 HAWP 패키지를 import 경로에 등록한다.

이 모듈을 import 하면 부수효과로 sys.path 에 ``models/vendor/hawp`` 가 추가된다.
HAWP 내부 모듈(``from hawp.fsl.config import cfg`` 등)을 쓰기 전에 반드시 먼저
import 되어야 한다 (model 모듈이 이를 보장한다).
"""

import sys
from pathlib import Path

# models/hawp_corner/_vendor.py → parent.parent == models/
VENDOR_HAWP = Path(__file__).resolve().parent.parent / "vendor" / "hawp"

if str(VENDOR_HAWP) not in sys.path:
    sys.path.insert(0, str(VENDOR_HAWP))

# HAWPv3 모델 설정 파일 (벤더 패키지와 함께 이동)
HAWP_CONFIG = VENDOR_HAWP / "hawp" / "ssl" / "config" / "hawpv3.yaml"
