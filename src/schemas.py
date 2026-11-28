"""Strict Pydantic schemas for structured annotation planning.

Defines the contract for multimodal Gemini responses: structured explanation steps,
timestamp alignment, intent classifications, bounding boxes in a normalized 0-1000 grid,
and visual styling parameters.
"""

from typing import List, Literal, Optional
from pydantic import BaseModel, Field, field_validator, model_validator


class StrokeStyle(BaseModel):
    """Visual rendering style for simulated handwriting or annotations."""

    color: str = Field(
        default="#1E88E5",
        description="Hex color code for the stroke (e.g., '#E53935' for red, '#1E88E5' for blue).",
    )
    stroke_width: float = Field(
        default=3.0,
        ge=0.5,
        description="Line thickness in pixels (typically 2.0 to 5.0).",
    )
    handwriting_jitter: float = Field(
        default=0.2,
        ge=0.0,
        le=1.0,
        description="Amount of simulated human-like jitter in range [0.0, 1.0].",
    )

    @field_validator("color")
    @classmethod
    def validate_hex_color(cls, v: str) -> str:
        """Ensure color is a valid 6-char or 3-char hex code."""
        cleaned = v.strip()
        if not cleaned.startswith("#"):
            cleaned = f"#{cleaned}"
        hex_digits = cleaned[1:]
        if len(hex_digits) not in (3, 6) or not all(c in "0123456789abcdefABCDEF" for c in hex_digits):
            return "#1E88E5"  # Fallback to standard Physics Wallah blue
        return cleaned


class DiagramPoint(BaseModel):
    """A labeled coordinate or vertex inside a voice-triggered diagram (0-1000 local scale)."""

    label: Optional[str] = Field(
        default=None,
        description="Point or vertex label (e.g., 'A(1, 2)', 'B(4, 6)', 'O').",
    )
    x: float = Field(
        ge=0.0,
        le=1000.0,
        description="Local normalized X coordinate within the diagram box (0-1000).",
    )
    y: float = Field(
        ge=0.0,
        le=1000.0,
        description="Local normalized Y coordinate within the diagram box (0-1000).",
    )


class DiagramSpec(BaseModel):
    """Structured specification for a voice-triggered geometric or physics diagram."""

    title: Optional[str] = Field(
        default=None,
        description="Optional short caption for the figure.",
    )
    points: List[DiagramPoint] = Field(
        default_factory=list,
        description="Key labeled vertices or plotted points in the diagram.",
    )
    x_label: Optional[str] = Field(
        default=None,
        description="Optional horizontal axis label (e.g., 'x' or 't').",
    )
    y_label: Optional[str] = Field(
        default=None,
        description="Optional vertical axis label (e.g., 'y' or 'v').",
    )
    z_label: Optional[str] = Field(
        default=None,
        description="Optional depth/third-axis label for 3D figures (e.g., 'z').",
    )
    annotations: List[str] = Field(
        default_factory=list,
        description="Short edge, angle, or vector labels (e.g., 'd = 5', '90 deg', 'mg').",
    )


class AnnotationStep(BaseModel):
    """A single discrete step in the teacher's mathematical derivation or explanation."""

    step_id: int = Field(
        ge=1,
        description="1-indexed sequence identifier for this explanation step.",
    )
    start_sec: float = Field(
        ge=0.0,
        description="Timestamp in seconds when the teacher begins speaking this step.",
    )
    end_sec: float = Field(
        ge=0.0,
        description="Timestamp in seconds when this step concludes in narration.",
    )
    spoken_summary: str = Field(
        min_length=1,
        description="Brief summary of what the teacher explains during this interval.",
    )
    intent: Literal[
        "underline",
        "highlight",
        "equation",
        "arrow",
        "box",
        "checkmark",
        "note",
        "diagram",
    ] = Field(
        description="Action type to perform on screen.",
    )
    text_or_equation: Optional[str] = Field(
        default=None,
        description="Exact formula, step text, or label to render (e.g. 'v = ds/dt', '12t - 3t^2 = 0').",
    )
    diagram_type: Optional[
        Literal[
            "coordinate_axes",
            "triangle",
            "circle",
            "number_line",
            "free_body",
            "vector_diagram",
            "graph",
            "custom",
        ]
    ] = Field(
        default=None,
        description="Figure type when intent == 'diagram'; otherwise null.",
    )
    diagram_spec: Optional[DiagramSpec] = Field(
        default=None,
        description="Structured figure primitives (points, axes, labels) when intent == 'diagram'; otherwise null.",
    )
    region_hint: Literal[
        "question_equation",
        "option_area",
        "right_workspace",
        "bottom_workspace",
        "custom",
    ] = Field(
        default="bottom_workspace",
        description="Semantic screen region where the annotation should be placed.",
    )
    norm_box: List[float] = Field(
        min_length=4,
        max_length=4,
        description="Normalized coordinates [x_min, y_min, x_max, y_max] on a 0–1000 scale.",
    )
    stroke_style: StrokeStyle = Field(
        default_factory=StrokeStyle,
        description="Stroke color, line thickness, and simulated handwriting jitter.",
    )

    @model_validator(mode="after")
    def validate_step_consistency(self) -> "AnnotationStep":
        """Validate bounding box coordinate order and timestamp ordering."""
        # Validate norm_box clamp and ordering
        x_min, y_min, x_max, y_max = self.norm_box
        x_min = max(0.0, min(1000.0, float(x_min)))
        x_max = max(0.0, min(1000.0, float(x_max)))
        y_min = max(0.0, min(1000.0, float(y_min)))
        y_max = max(0.0, min(1000.0, float(y_max)))

        # Ensure min <= max
        if x_min > x_max:
            x_min, x_max = x_max, x_min
        if y_min > y_max:
            y_min, y_max = y_max, y_min

        self.norm_box = [round(x_min, 1), round(y_min, 1), round(x_max, 1), round(y_max, 1)]

        # Ensure start_sec < end_sec
        if self.end_sec <= self.start_sec:
            self.end_sec = self.start_sec + 0.5

        return self


class AnnotationPlan(BaseModel):
    """Complete structured explanation and annotation plan for the numerical."""

    question_summary: str = Field(
        min_length=1,
        description="Concise summary of the problem, given variables, and target quantity/option.",
    )
    problem_type: Optional[str] = Field(
        default=None,
        description="Broad physics category (e.g., 'Kinematics 1D', 'Rotational Motion', 'Thermodynamics').",
    )
    steps: List[AnnotationStep] = Field(
        default_factory=list,
        description="Chronologically ordered sequence of teacher steps and handwriting instructions.",
    )
