class MetARoundBaseError(Exception):
    """프로젝트 기본 예외."""


class ModelLoadError(MetARoundBaseError):
    """AI 모델 가중치 로드 실패."""


class ModelInferenceError(MetARoundBaseError):
    """AI 모델 추론 실패."""


class RepositoryError(MetARoundBaseError):
    """영속성 계층 오류."""


class RoomNotFoundError(MetARoundBaseError):
    """방 엔티티를 찾을 수 없을 때."""
