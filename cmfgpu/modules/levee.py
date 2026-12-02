# LICENSE HEADER MANAGED BY add-license-header
# Copyright (c) 2025 Shengyu Kang (Wuhan University)
# Licensed under the Apache License, Version 2.0
# http://www.apache.org/licenses/LICENSE-2.0
#

"""
Levee module definitions for CaMa-Flood-GPU.
"""

from __future__ import annotations

from typing import ClassVar, Literal, Self

import torch
from hydroforge.model import (
    AbstractModule,
    CoordinateField,
    ReferenceField,
    ReferenceIndexField,
    TensorField,
    computed_field,
    computed_tensor_field,
    module_ref,
)
from pydantic import model_validator

from cmfgpu.modules.base import BaseModule
from cmfgpu.phys.flood_stage import levee_stage


def LeveeField(
    description: str,
    shape: tuple[str, ...] = ("num_levees",),
    dtype: Literal["float", "int", "idx", "bool"] = "float",
    dim_coords: str | None = "levee_id",
    category: Literal["topology", "param", "init_state"] = "param",
    mode: Literal["device", "cpu", "discard"] = "device",
    **kwargs,
):
    return TensorField(
        description=description,
        shape=shape,
        dtype=dtype,
        dim_coords=dim_coords,
        category=category,
        mode=mode,
        **kwargs,
    )


def computed_levee_field(
    description: str,
    shape: tuple[str, ...] = ("num_levees",),
    dtype: Literal["float", "int", "idx", "bool"] = "float",
    dim_coords: str | None = "levee_id",
    category: Literal[
        "topology", "derived_param", "state", "virtual"
    ] = "derived_param",
    expr: str | None = None,
    **kwargs,
):
    return computed_tensor_field(
        description=description,
        shape=shape,
        dtype=dtype,
        dim_coords=dim_coords,
        category=category,
        expr=expr,
        **kwargs,
    )


class LeveeModule(AbstractModule):
    """Container for levee-related tensors."""

    module_name: ClassVar[str] = "levee"
    description: ClassVar[str] = (
        "Levee protection parameters and stage thresholds (protected storage "
        "and depth states live on base)"
    )
    base = module_ref(BaseModule)

    # ------------------------------------------------------------------ #
    # Levee metadata and topology
    # ------------------------------------------------------------------ #

    levee_catchment_id: torch.Tensor = ReferenceField(
        description="Catchment ID hosting each levee",
        dtype="int",
        shape=("num_levees",),
        dim_coords="levee_id",
        references="catchment_id",
        is_key=True,
    )

    levee_id: torch.Tensor = CoordinateField(
        description="Unique ID for each levee",
        dtype="int",
        shape=("num_levees",),
        partition_by="levee_catchment_id",
    )

    # ------------------------------------------------------------------ #
    # Static levee parameters (num_levees)
    # ------------------------------------------------------------------ #
    levee_crown_height: torch.Tensor = LeveeField(
        description=(
            "Levee crown height above river bankfull (catchment_elevation); "
            "clamped to at least levee_base_height when used"
        ),
        units="m",
        category="param",
        gt=0,
    )

    levee_fraction: torch.Tensor = LeveeField(
        description="Relative distance between river and levee (0 close to channel, 1 far end)",
        units="1",
        category="param",
        ge=0,
        lt=1,
    )

    # ------------------------------------------------------------------ #
    # Computed scalars, topology, and derived parameters
    # ------------------------------------------------------------------ #
    @computed_field(description="Total number of levees")
    def num_levees(self) -> int:
        return self.levee_catchment_id.shape[0]

    levee_catchment_idx = ReferenceIndexField("levee_catchment_id")

    @computed_tensor_field(
        description="Boolean mask for catchments governed by levee physics",
        shape=("base.num_catchments",),
        dtype="bool",
        dim_coords="base.catchment_id",
        category="topology",
    )
    def is_levee(self) -> torch.Tensor:
        mask = torch.zeros(
            self.base.catchment_id.shape[0],
            dtype=torch.bool,
            device=self.base.catchment_id.device,
        )
        mask[self.levee_catchment_idx] = True
        return mask

    def _flood_depth_table(self) -> torch.Tensor:
        """Catchment-major view of the device-resident level-major table.

        The input table lives on the CPU after initialization, so derived
        levee thresholds read the resident copy and a parameter change can
        re-derive them without a host transfer.
        """
        return self.base.flood_depth_table_soa.transpose(-2, -1)

    def _interp_lookup(
        self, table: torch.Tensor, position: torch.Tensor
    ) -> torch.Tensor:
        # table: (N, M) or (T, N, M)
        # position: (L,) or (T, L)

        # Gather rows for levees
        rows = self.gather_tensor(
            table,
            self.levee_catchment_idx,
            batched=self.base.is_batched("flood_depth_table_soa"),
        )
        # rows: (L, M) or (T, L, M)

        # Clamp position to valid range [0, num_flood_levels]
        position = torch.clamp(position, 0.0, float(self.base.num_flood_levels))

        lower = torch.floor(position).to(torch.int32)
        upper = lower + 1

        frac = position - lower

        # Map virtual indices 0..M to table indices -1..M-1 (M = num_flood_levels)
        # Virtual index 0 -> 0.0 value
        # Virtual index k (>0) -> rows[..., k-1]

        # Lower value
        lower_idx_table = lower - 1
        lower_is_zero = lower == 0
        # Clamp negative index to 0 for gather (will be masked out)
        lower_gather_idx = torch.clamp(lower_idx_table, min=0)

        # Handle broadcasting for gather
        # We need rows and indices to have compatible shapes for gather
        # rows: (L, M) or (T, L, M)
        # lower_gather_idx: (L,) or (T, L)

        # Case 1: rows is batched (T, L, M), index is shared (L,) -> Expand index to (T, L)
        if rows.ndim == 3 and lower_gather_idx.ndim == 1:
            target_shape = (rows.shape[0], rows.shape[1])
            lower_gather_idx = lower_gather_idx.expand(target_shape)
            lower_is_zero = lower_is_zero.expand(target_shape)

        # Case 2: rows is shared (L, M), index is batched (T, L) -> Expand rows to (T, L, M)
        elif rows.ndim == 2 and lower_gather_idx.ndim == 2:
            target_shape = (lower_gather_idx.shape[0], rows.shape[0], rows.shape[1])
            rows = rows.expand(target_shape)

        lower_val_from_table = rows.gather(-1, lower_gather_idx.unsqueeze(-1)).squeeze(
            -1
        )
        zero = torch.tensor(0.0, device=rows.device, dtype=rows.dtype)
        lower_val = torch.where(lower_is_zero, zero, lower_val_from_table)

        # Upper value
        upper_idx_table = upper - 1
        upper_idx_table = torch.clamp(
            upper_idx_table, max=self.base.num_flood_levels - 1
        )

        # Ensure upper_idx_table matches rows shape (which might have been expanded above)
        if rows.ndim == 3 and upper_idx_table.ndim == 1:
            target_shape = (rows.shape[0], rows.shape[1])
            upper_idx_table = upper_idx_table.expand(target_shape)

        upper_val = rows.gather(-1, upper_idx_table.unsqueeze(-1)).squeeze(-1)

        return (lower_val + frac * (upper_val - lower_val)).contiguous()

    @computed_levee_field(
        description="Levee base height above river bankfull (catchment_elevation)",
        units="m",
        category="derived_param",
    )
    def levee_base_height(self) -> torch.Tensor:
        # Derived during construction: keep a NaN fraction (rejected by the
        # validator) out of the table gather.
        fraction = torch.nan_to_num(self.levee_fraction, nan=0.0)
        return self._interp_lookup(
            self._flood_depth_table(),
            fraction * self.base.num_flood_levels,
        )

    def _profile_storage(
        self, height: torch.Tensor, *, at_levee_layer: bool = False,
    ) -> torch.Tensor:
        """Integrate the flood profile in the stage formula's original order.

        With ``at_levee_layer=True``, the layer-search threshold captures the
        running base storage at the levee layer inside the loop, before
        subsequent layers or the post-loop extrapolation used by the final
        base storage.
        """
        length, width, area = (
            self.gather_tensor(
                getattr(self.base, name), self.levee_catchment_idx,
                batched=self.base.is_batched(name),
            )
            for name in ("river_length", "river_width", "catchment_area")
        )
        table = self.gather_tensor(
            self._flood_depth_table(), self.levee_catchment_idx,
            batched=self.base.is_batched("flood_depth_table_soa"),
        )
        levels = length.new_tensor(self.base.num_flood_levels)
        increment = (area / length) / levels
        river_max = self.levee_river_max_storage
        current = river_max
        previous_height = torch.zeros_like(river_max)
        storage = river_max
        found = torch.zeros_like(river_max, dtype=torch.bool)
        layer_storage = torch.zeros_like(river_max)
        levee_layer = (self.levee_fraction * self.base.num_flood_levels).to(torch.int32)
        for level in range(self.base.num_flood_levels):
            depth = table[..., level]
            segment = depth - previous_height
            middle_width = width + 0.5 * increment
            next_storage = current + length * middle_width * segment
            inside = ~found & (height > previous_height) & (height <= depth)
            ratio = (height - previous_height) / segment
            storage = torch.where(
                inside,
                current + length * (width + 0.5 * ratio * increment) * (ratio * segment),
                storage,
            )
            found = found | inside
            if at_levee_layer:
                layer_storage = torch.where(level == levee_layer, storage, layer_storage)
            current = next_storage
            previous_height = depth
            width = width + increment
        if at_levee_layer:
            return layer_storage
        extra = current + length * width * (height - previous_height)
        return torch.where(found, storage, torch.where(height > previous_height, extra, river_max))

    def _storage_to_crown(self, base_storage: torch.Tensor) -> torch.Tensor:
        """River-side storage at the effective crown, from a base threshold."""
        length, width, area = (
            self.gather_tensor(
                getattr(self.base, name), self.levee_catchment_idx,
                batched=self.base.is_batched(name),
            )
            for name in ("river_length", "river_width", "catchment_area")
        )
        distance = self.levee_fraction * (area / length)
        crown = torch.maximum(self.levee_crown_height, self.levee_base_height)
        return base_storage + (distance + width) * (crown - self.levee_base_height) * length

    @computed_levee_field(description="River bankfull storage at levees", units="m3", output="disabled")
    def levee_river_max_storage(self) -> torch.Tensor:
        length, width, height = (
            self.gather_tensor(
                getattr(self.base, name), self.levee_catchment_idx,
                batched=self.base.is_batched(name),
            )
            for name in ("river_length", "river_width", "river_height")
        )
        storage = length * width * height
        # Expand to (ensemble_size, num_levees) even for shared geometry so all
        # five derived levee-threshold storage arrays carry a member axis for
        # per-member kernel indexing.
        if self.ensemble_size is not None:
            storage = storage.expand(self.ensemble_size, self.num_levees).contiguous()
        return storage

    @computed_levee_field(description="Storage at the levee base", units="m3", output="disabled")
    def levee_base_storage(self) -> torch.Tensor:
        return self._profile_storage(self.levee_base_height)

    @computed_levee_field(description="River-side storage at the levee crown", units="m3", output="disabled")
    def levee_top_storage(self) -> torch.Tensor:
        return self._storage_to_crown(self.levee_base_storage)

    @computed_levee_field(description="Unprotected profile storage at the crown", units="m3", output="disabled")
    def levee_fill_storage(self) -> torch.Tensor:
        crown = torch.maximum(self.levee_crown_height, self.levee_base_height)
        return self._profile_storage(crown)

    @computed_levee_field(description="Crown storage observed inside the levee-layer search", units="m3", output="disabled")
    def levee_layer_top_storage(self) -> torch.Tensor:
        return self._storage_to_crown(
            self._profile_storage(self.levee_base_height, at_levee_layer=True),
        )

    def diagnose_levee_stage(self) -> None:
        """Repartition water and update levels in levee cells in place."""
        levee_stage(self)

    # ------------------------------------------------------------------ #
    # Validators
    # ------------------------------------------------------------------ #
    @model_validator(mode="after")
    def validate_parameters(self) -> Self:
        num_invalid = int((~torch.isfinite(self.levee_base_height)).sum().item())
        if num_invalid > 0:
            raise ValueError(f"{num_invalid} levees have a non-finite base height")
        return self
