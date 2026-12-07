from dataclasses import dataclass, field
from uuid import UUID, uuid4


@dataclass
class Edge:
    id: UUID = field(default_factory=uuid4)
    start_vertex_id: UUID = field(default_factory=uuid4)
    end_vertex_id: UUID = field(default_factory=uuid4)
