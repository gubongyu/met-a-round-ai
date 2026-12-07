import enum
from datetime import datetime
from uuid import UUID, uuid4

from sqlalchemy import (
    JSON,
    Boolean,
    DateTime,
    Enum,
    Float,
    ForeignKey,
    ForeignKeyConstraint,
    Integer,
    String,
    func,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.infrastructure.persistence.database import Base


class DataSource(str, enum.Enum):
    AI        = "ai"
    CORRECTED = "corrected"
    FINAL     = "final"      # Phase 2 정합 결과


class RoomORM(Base):
    __tablename__ = "rooms"

    id: Mapped[UUID] = mapped_column(primary_key=True, default=uuid4)
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    user_id: Mapped[UUID] = mapped_column(nullable=False)
    status: Mapped[str] = mapped_column(String(50), nullable=False, default="analyzing")
    image_paths: Mapped[list] = mapped_column(JSON, nullable=False, default=list)
    is_corrected: Mapped[bool] = mapped_column(Boolean, default=False)
    # analyze 재구성 메타 (카메라·평면·v_up) — 수정본 3D lift 용
    recon_meta: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(
        DateTime, server_default=func.now(), onupdate=func.now()
    )

    vertices: Mapped[list["VertexORM"]] = relationship(
        back_populates="room", cascade="all, delete-orphan"
    )
    edges: Mapped[list["EdgeORM"]] = relationship(
        back_populates="room", cascade="all, delete-orphan"
    )


class VertexORM(Base):
    __tablename__ = "vertices"

    # 같은 논리 정점이 AI/CORRECTED/FINAL 로 공존하므로 PK 는 (id, source) 복합키.
    # (사용자 보정본은 AI 정점 id 를 그대로 재사용하므로 id 단독 PK 면 충돌한다.)
    id: Mapped[UUID] = mapped_column(primary_key=True, default=uuid4)
    source: Mapped[DataSource] = mapped_column(
        Enum(DataSource), primary_key=True, nullable=False, default=DataSource.AI
    )
    room_id: Mapped[UUID] = mapped_column(ForeignKey("rooms.id", ondelete="CASCADE"))
    x: Mapped[float] = mapped_column(Float, nullable=False)
    y: Mapped[float] = mapped_column(Float, nullable=False)
    z: Mapped[float] = mapped_column(Float, nullable=False)
    image_index: Mapped[int | None] = mapped_column(Integer, nullable=True)
    # 2D 투영점 → 원본 3D(FINAL) vertex 연결. 3D 점 자신은 NULL. FK 미설정(FINAL 재작성 시 무결성 부담 회피).
    source_vertex_id: Mapped[UUID | None] = mapped_column(nullable=True)

    room: Mapped["RoomORM"] = relationship(back_populates="vertices")


class EdgeORM(Base):
    __tablename__ = "edges"

    # vertices 가 복합 PK (id, source) 이므로 edge→vertex FK 도 복합으로 맞춘다.
    # 한 엣지의 source 는 그 양 끝 정점의 source 와 일치한다 (AI 엣지 = AI 정점).
    __table_args__ = (
        ForeignKeyConstraint(
            ["start_vertex_id", "source"], ["vertices.id", "vertices.source"]
        ),
        ForeignKeyConstraint(
            ["end_vertex_id", "source"], ["vertices.id", "vertices.source"]
        ),
    )

    id: Mapped[UUID] = mapped_column(primary_key=True, default=uuid4)
    source: Mapped[DataSource] = mapped_column(
        Enum(DataSource), primary_key=True, nullable=False, default=DataSource.AI
    )
    room_id: Mapped[UUID] = mapped_column(ForeignKey("rooms.id", ondelete="CASCADE"))
    start_vertex_id: Mapped[UUID] = mapped_column(nullable=False)
    end_vertex_id: Mapped[UUID] = mapped_column(nullable=False)

    room: Mapped["RoomORM"] = relationship(back_populates="edges")
