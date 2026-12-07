"""ADE20K(Mask2Former) 구조 라벨 상수.

세그멘테이션 모델이 바뀌면 이 상수만 갱신하면 전체 파이프라인이 따라간다.
"""

# Mask2Former(ADE20K) 라벨 인덱스
WALL = 0
FLOOR = 3
CEILING = 5

# 구조면(벽/바닥/천장) 집합 — 코너 게이팅에 사용
STRUCTURAL_LABELS = {WALL, FLOOR, CEILING}
