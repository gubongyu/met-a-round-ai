import numpy as np

from models.hybrid_consensus.consensus import (
    _ray,
    _ray_plane,
    assemble_hybrid,
    cluster_visibility,
    consensus_cluster,
    lift_detections,
)

TC, BC = "wall-ceiling", "wall-floor"


def _two_view_setup():
    """정면/우측 두 뷰. world_points 는 z=3 평면(정면 뷰 기준)."""
    H, W = 100, 100
    K = np.array([[100.0, 0, 50], [0, 100.0, 50], [0, 0, 1]])
    I = np.hstack([np.eye(3), np.zeros((3, 1))])  # noqa: E741  # 뷰0: world=cam
    R1 = np.eye(3)                                        # 뷰1: x 로 1 이동
    t1 = np.array([[-1.0], [0], [0]])
    extr = np.stack([I, np.hstack([R1, t1])])
    intr = np.stack([K, K])
    wp = np.zeros((2, H, W, 3))
    for i, (R, t) in enumerate([(np.eye(3), np.zeros(3)), (R1, t1[:, 0])]):
        us, vs = np.meshgrid(np.arange(W), np.arange(H))
        z = 3.0
        x = (us - 50) / 100 * z
        y = (vs - 50) / 100 * z
        cam = np.stack([x, y, np.full_like(x, z)], -1)
        wp[i] = (cam - t) @ R  # world = R^T (cam - t), R=I 이므로 단순화
    return {"world_points": wp, "extr": extr, "intr": intr, "conf": None}, (W, H)


def _depth_maps(Z):
    """뷰별 카메라 z depth map (가림 검사용)."""
    WP, extr = Z["world_points"], Z["extr"]
    N, H, W = WP.shape[:3]
    maps = []
    for i in range(N):
        R, t = extr[i][:, :3], extr[i][:, 3]
        maps.append((WP[i].reshape(-1, 3) @ R.T + t)[:, 2].reshape(H, W))
    return maps


class TestRayPlane:
    def test_ray_hits_floor_plane(self):
        C, d = _ray(np.eye(3), np.zeros(3), np.eye(3), 0.0, 0.0)
        # 평면 y = 2 (n=[0,1,0], off=-2), ray dir=(0,0,1) 은 미교차
        assert _ray_plane(C, d, (np.array([0.0, 1.0, 0]), -2.0)) is None

    def test_ray_down_hits(self):
        C = np.zeros(3)
        d = np.array([0.0, 1.0, 0.0])
        X = _ray_plane(C, d, (np.array([0.0, 1.0, 0.0]), -2.0))
        assert X is not None and abs(X[1] - 2.0) < 1e-9


class TestLiftAndCluster:
    def test_same_corner_two_views_clusters_to_one(self):
        Z, (W, H) = _two_view_setup()
        # world (0.5, -0.5, 3) 을 두 뷰에 투영한 픽셀
        # view0 픽셀: world_x=(u-50)/100*3 → u=66.7; view1 픽셀: world_x=(u-50)/100*3+1
        det0 = {"pt": (int(50 + 0.5 / 3 * 100), int(50 - 0.5 / 3 * 100)),
                "type": TC, "inferred": False}
        det1 = {"pt": (int(50 - 0.5 / 3 * 100), int(50 - 0.5 / 3 * 100)),
                "type": TC, "inferred": False}
        lifted, passthrough = lift_detections(
            [[det0], [det1]], Z, [(W, H), (W, H)], None)
        assert len(lifted) == 2 and passthrough == []
        clusters = consensus_cluster(lifted, r3d=0.3)
        assert len(clusters) == 1 and clusters[0]["n"] == 2

    def test_view_disjoint_clustering(self):
        Z, (W, H) = _two_view_setup()
        # 같은 뷰의 아주 가까운 두 검출은 한 클러스터로 병합 금지
        d1 = {"pt": (50, 50), "type": TC, "inferred": False}
        d2 = {"pt": (51, 50), "type": TC, "inferred": False}
        lifted, _ = lift_detections([[d1, d2], []], Z, [(W, H), (W, H)], None)
        clusters = consensus_cluster(lifted, r3d=1.0)
        assert len(clusters) == 2


class TestVisibility:
    def test_cluster_visible_in_both_views(self):
        Z, (W, H) = _two_view_setup()
        # world (0.5, -0.5, 3): 두 뷰 frustum 안 (여백 12px 통과) 이며 표면 위(가림 없음)
        cluster = {"X": np.array([0.5, -0.5, 3.0]), "type": TC, "views": {0}}
        vis = cluster_visibility(cluster, Z, _depth_maps(Z))
        assert vis == {0, 1}

    def test_bc_skips_occlusion_check(self):
        Z, (W, H) = _two_view_setup()
        # 표면(z=3) 뒤의 BC (z=5) — TC 라면 가림으로 탈락하나 BC 는 amodal 이라 보임
        cluster = {"X": np.array([0.0, 0.0, 5.0]), "type": BC, "views": {0}}
        vis = cluster_visibility(cluster, Z, _depth_maps(Z))
        assert vis == {0, 1}

    def test_tc_occluded_dropped(self):
        Z, (W, H) = _two_view_setup()
        # 표면(z=3) 뒤의 TC (z=5) — depth 가림으로 두 뷰 모두 탈락
        cluster = {"X": np.array([0.0, 0.0, 5.0]), "type": TC, "views": set()}
        vis = cluster_visibility(cluster, Z, _depth_maps(Z))
        assert vis == set()


class TestAssembleHybrid:
    def test_single_view_confident_miss_dropped(self):
        Z, (W, H) = _two_view_setup()
        # world (0, 0, 3): 두 뷰 모두 가시. 뷰0 에서만 검출된 단일뷰 클러스터.
        # 뷰1 후보 풀에 대응이 없음 → confident miss ≥ 2? min_vis_miss 기본 2.
        # others = {1} 만이라 miss 1 < 2 → 유지된다. min_vis_miss=1 로 확신 부정 검증.
        det = {"pt": (50, 50), "type": TC, "inferred": False}
        lifted, _ = lift_detections([[det], []], Z, [(W, H), (W, H)], None)
        clusters = consensus_cluster(lifted, r3d=0.3)
        assert len(clusters) == 1 and clusters[0]["views"] == {0}
        cand_pools = [{TC: [], BC: []}, {TC: [], BC: []}]  # 뷰1 후보 풀 비어있음
        per_view = assemble_hybrid(clusters, Z, [(W, H), (W, H)],
                                   _depth_maps(Z), cand_pools, min_vis_miss=1)
        # 뷰1 가시인데 후보 부재 → 확신 있는 부정 → 클러스터 제거
        assert per_view[0] == [] and per_view[1] == []

    def test_two_view_consensus_kept_and_transferred(self):
        Z, (W, H) = _two_view_setup()
        # world (0, 0, 3) 을 두 뷰에 검출: 2뷰 합의 클러스터
        # view1 픽셀: world_x=(u-50)/100*3+1=0 → u=16.7
        det0 = {"pt": (50, 50), "type": TC, "inferred": False}
        det1 = {"pt": (int(50 - 1.0 / 3 * 100), 50), "type": TC, "inferred": False}
        lifted, _ = lift_detections([[det0], [det1]], Z, [(W, H), (W, H)], None)
        clusters = consensus_cluster(lifted, r3d=0.3)
        assert len(clusters) == 1 and clusters[0]["n"] == 2
        cand_pools = [{TC: [], BC: []}, {TC: [], BC: []}]
        per_view = assemble_hybrid(clusters, Z, [(W, H), (W, H)],
                                   _depth_maps(Z), cand_pools)
        # 원 검출은 두 뷰 모두 유지 (support=2)
        assert len(per_view[0]) == 1 and len(per_view[1]) == 1
        assert per_view[0][0]["support"] == 2
        assert per_view[0][0]["pt"] == (50, 50)

    def test_two_view_transfer_to_missing_view(self):
        Z, (W, H) = _two_view_setup()
        # 3뷰로 확장: 뷰0,1 검출 → 미검출 뷰2 로 후보 승격 transfer
        H2, W2 = 100, 100
        K = Z["intr"][0]
        # 뷰2: x 로 0.5 이동한 카메라 (world_x=(u-50)/100*3+0.5)
        R2 = np.eye(3)
        t2 = np.array([-0.5, 0, 0])
        extr = np.concatenate([Z["extr"], np.hstack([R2, t2[:, None]])[None]])
        intr = np.concatenate([Z["intr"], K[None]])
        # 뷰2 world_points: z=3 평면 (뷰0 좌표계 world)
        us, vs = np.meshgrid(np.arange(W2), np.arange(H2))
        z = 3.0
        x = (us - 50) / 100 * z
        y = (vs - 50) / 100 * z
        cam = np.stack([x, y, np.full_like(x, z)], -1)
        wp2 = (cam - t2) @ R2
        WP = np.concatenate([Z["world_points"], wp2[None]])
        Z3 = {"world_points": WP, "extr": extr, "intr": intr, "conf": None}
        det0 = {"pt": (50, 50), "type": TC, "inferred": False}
        det1 = {"pt": (int(50 - 1.0 / 3 * 100), 50), "type": TC, "inferred": False}
        lifted, _ = lift_detections(
            [[det0], [det1], []], Z3, [(W2, H2)] * 3, None)
        clusters = consensus_cluster(lifted, r3d=0.3)
        assert clusters[0]["views"] == {0, 1}
        # 뷰2 후보 풀에 world(0,0,3) 투영 근처 후보 배치 → 후보 승격 transfer
        u2 = 50 - 0.5 / 3 * 100  # ~33.3
        cand_pools = [{TC: [], BC: []}, {TC: [], BC: []},
                      {TC: [(u2, 50.0)], BC: []}]
        per_view = assemble_hybrid(clusters, Z3, [(W2, H2)] * 3,
                                   _depth_maps(Z3), cand_pools)
        # 미검출 뷰2 로 transfer 발생 (후보 위치로 스냅)
        assert len(per_view[2]) == 1
        assert per_view[2][0]["support"] == 2
        assert per_view[2][0]["pt"] == (int(round(u2)), 50)
