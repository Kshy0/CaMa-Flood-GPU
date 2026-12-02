# LICENSE HEADER MANAGED BY add-license-header
# Copyright (c) 2025 Shengyu Kang (Wuhan University)
# Licensed under the Apache License, Version 2.0
# http://www.apache.org/licenses/LICENSE-2.0
#

import triton
import triton.language as tl
from hydroforge.kernels import triton_math as hm

from cmfgpu import config as _constants

BACKFLOW_STORAGE_FRACTION = tl.constexpr(_constants.BACKFLOW_STORAGE_FRACTION)
ROUTING_SLOPE_LIMIT = tl.constexpr(_constants.ROUTING_SLOPE_LIMIT)
DISABLED_BIFURCATION_ELEVATION = tl.constexpr(
    _constants.DISABLED_BIFURCATION_ELEVATION
)


@triton.jit
def compute_bifurcation_outflow_kernel(
    # Indices and configuration
    bifurcation_catchment_idx_ptr,                          # *i32: Catchment indices
    bifurcation_downstream_idx_ptr,                         # *i32: Downstream indices
    bifurcation_manning_ptr,                    # *f32: Bifurcation Manning coefficient
    bifurcation_outflow_ptr,                    # *f32: Bifurcation outflow (in/out)
    bifurcation_width_ptr,                      # *f32: Bifurcation width
    bifurcation_length_ptr,                     # *f32: Bifurcation length
    bifurcation_elevation_ptr,                  # *f32: Bifurcation elevation
    bifurcation_cross_section_depth_ptr,   # *f32: Bifurcation cross-section depth
    river_depth_ptr,                            # *f32: River depth
    river_bed_elevation_ptr,                    # *f32: River bed elevation
    river_storage_ptr,                          # *f64: River storage
    flood_storage_ptr,                          # *f64: Flood storage
    outgoing_storage_ptr,                       # *f64: Outgoing storage (in/out)
    gravity: tl.constexpr,                      # f32: Gravity constant
    time_step_ptr,                                  # *f32: Time step
    num_bifurcation_paths: tl.constexpr,        # Total number of bifurcation paths
    num_bifurcation_levels: tl.constexpr,       # int: Number of bifurcation levels    
    BLOCK_SIZE: tl.constexpr,                   # Block size
    num_catchments: tl.constexpr,
    is_dam_related_ptr=None,                    # *bool: dam-related catchment mask
    HAS_RESERVOIR: tl.constexpr = False,        # whether the reservoir module is active
):
    _ = num_catchments
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < num_bifurcation_paths
    time_step = tl.load(time_step_ptr)
    
    # Load indices
    # Topology is never batched
    bifurcation_catchment_idx = tl.load(bifurcation_catchment_idx_ptr + offs, mask=mask, other=0)
    bifurcation_downstream_idx = tl.load(bifurcation_downstream_idx_ptr + offs, mask=mask, other=0)

    # Reservoir operation closes paths whose upstream or downstream cell is dam-related.
    if HAS_RESERVOIR:
        bifurcation_closed = (
            tl.load(is_dam_related_ptr + bifurcation_catchment_idx, mask=mask, other=0) != 0
        ) | (tl.load(is_dam_related_ptr + bifurcation_downstream_idx, mask=mask, other=0) != 0)
    
    # Load bifurcation properties
    bifurcation_length = tl.load(bifurcation_length_ptr + offs, mask=mask, other=0.0)
    
    # Derive diagnostics from persistent state without workspace tensors.
    # D2SFCELV = D2RIVDPH + D2RIVELV, with D2RIVELV = D2ELEVTN - D2RIVHGT
    # precomputed as river_bed_elevation.
    bifurcation_water_surface_elevation = (
        tl.load(river_depth_ptr + bifurcation_catchment_idx, mask=mask, other=0.0)
        + tl.load(river_bed_elevation_ptr + bifurcation_catchment_idx, mask=mask, other=0.0)
    )
    bifurcation_water_surface_elevation_downstream = (
        tl.load(river_depth_ptr + bifurcation_downstream_idx, mask=mask, other=0.0)
        + tl.load(river_bed_elevation_ptr + bifurcation_downstream_idx, mask=mask, other=0.0)
    )
    max_bifurcation_water_surface_elevation = tl.maximum(bifurcation_water_surface_elevation, bifurcation_water_surface_elevation_downstream)

    # Bifurcation slope (clamped similarly to flood slope)
    bifurcation_slope = hm.divide(bifurcation_water_surface_elevation - bifurcation_water_surface_elevation_downstream, bifurcation_length)
    bifurcation_slope = hm.clamp(bifurcation_slope, -ROUTING_SLOPE_LIMIT, ROUTING_SLOPE_LIMIT)

    sum_bifurcation_outflow = tl.zeros_like(bifurcation_length)

    for level in tl.static_range(num_bifurcation_levels):
        level_idx = offs * num_bifurcation_levels + level
        bifurcation_elevation = tl.load(bifurcation_elevation_ptr + level_idx, mask=mask, other=0.0)
        if HAS_RESERVOIR:
            bifurcation_elevation = tl.where(
                bifurcation_closed, DISABLED_BIFURCATION_ELEVATION, bifurcation_elevation
            )
        # Calculate bifurcation cross-section depth
        updated_bifurcation_cross_section_depth = tl.maximum(max_bifurcation_water_surface_elevation - bifurcation_elevation, 0.0)
        csd_active = mask & (updated_bifurcation_cross_section_depth > 0.0)
        updated_bifurcation_outflow = tl.zeros_like(bifurcation_length)
        if tl.sum(csd_active.to(tl.int32), 0) > 0:
            bifurcation_cross_section_depth = tl.load(
                bifurcation_cross_section_depth_ptr + level_idx, mask=csd_active, other=0.0
            )
            # Calculate semi-implicit flow depth for bifurcation
            bifurcation_semi_implicit_flow_depth = hm.sqrt(
                updated_bifurcation_cross_section_depth
                * hm.at_least(bifurcation_cross_section_depth, 0.01)
            )
            bifurcation_condition = bifurcation_semi_implicit_flow_depth > hm.constant(1e-5, bifurcation_semi_implicit_flow_depth)
            active_flow = mask & bifurcation_condition
            if tl.sum(active_flow.to(tl.int32), 0) > 0:
                bifurcation_manning = tl.load(bifurcation_manning_ptr + level_idx, mask=active_flow, other=0.0)
                bifurcation_width = tl.load(bifurcation_width_ptr + level_idx, mask=active_flow, other=1.0)
                bifurcation_outflow = tl.load(bifurcation_outflow_ptr + level_idx, mask=active_flow, other=0.0)

                unit_bifurcation_outflow = hm.divide(bifurcation_outflow, bifurcation_width)
                numerator = bifurcation_width * (
                    unit_bifurcation_outflow + gravity * time_step 
                    * bifurcation_semi_implicit_flow_depth * bifurcation_slope
                )
                denominator = 1.0 + gravity * time_step * (bifurcation_manning * bifurcation_manning) * tl.abs(unit_bifurcation_outflow) \
                            * hm.divide(1.0, bifurcation_semi_implicit_flow_depth * bifurcation_semi_implicit_flow_depth * hm.cbrt(bifurcation_semi_implicit_flow_depth))
                updated_bifurcation_outflow = tl.where(
                    bifurcation_condition, hm.divide(numerator, denominator), 0.0
                )
        sum_bifurcation_outflow += updated_bifurcation_outflow
        tl.store(bifurcation_cross_section_depth_ptr + level_idx, updated_bifurcation_cross_section_depth, mask=mask)
        tl.store(bifurcation_outflow_ptr + level_idx, updated_bifurcation_outflow, mask=mask)
    # v4.23 storage-change limiter; load storages and rescale levels only when needed.
    active_path = mask & (sum_bifurcation_outflow != 0.0)
    if tl.sum(active_path.to(tl.int32), 0) > 0:
        bifurcation_total_storage = hm.to_compute(
            tl.load(river_storage_ptr + bifurcation_catchment_idx, mask=active_path, other=0.0)
            + tl.load(flood_storage_ptr + bifurcation_catchment_idx, mask=active_path, other=0.0),
            bifurcation_length,
        )
        bifurcation_total_storage_downstream = hm.to_compute(
            tl.load(river_storage_ptr + bifurcation_downstream_idx, mask=active_path, other=0.0)
            + tl.load(flood_storage_ptr + bifurcation_downstream_idx, mask=active_path, other=0.0),
            bifurcation_length,
        )
        limit_rate = tl.where(
            active_path,
            hm.at_most(hm.divide(BACKFLOW_STORAGE_FRACTION * tl.minimum(bifurcation_total_storage, bifurcation_total_storage_downstream), tl.abs(sum_bifurcation_outflow) * time_step), 1.0),
            1.0,
        )
        sum_bifurcation_outflow *= limit_rate
        if tl.sum((active_path & (limit_rate < 1.0)).to(tl.int32), 0) > 0:
            for level in tl.static_range(num_bifurcation_levels):
                level_idx = offs * num_bifurcation_levels + level
                updated_bifurcation_outflow = tl.load(bifurcation_outflow_ptr + level_idx, mask=mask)
                updated_bifurcation_outflow *= limit_rate
                tl.store(bifurcation_outflow_ptr + level_idx, updated_bifurcation_outflow, mask=mask)

        # P2STOOUT flows, multiplied by the step in compute_inflow.
        pos_flow = tl.maximum(sum_bifurcation_outflow, 0.0)
        neg_flow = tl.minimum(sum_bifurcation_outflow, 0.0)
        tl.atomic_add(outgoing_storage_ptr + bifurcation_catchment_idx, pos_flow, mask=mask & (pos_flow > 0.0), sem="relaxed")
        tl.atomic_add(outgoing_storage_ptr + bifurcation_downstream_idx, -neg_flow, mask=mask & (neg_flow < 0.0), sem="relaxed")

@triton.jit
def compute_bifurcation_inflow_kernel(
    # Indices and configuration
    bifurcation_catchment_idx_ptr,                          # *i32: Catchment indices
    bifurcation_downstream_idx_ptr,                         # *i32: Downstream indices
    limit_rate_ptr,                             # *f32: Limit rate
    bifurcation_outflow_ptr,                    # *f32: Bifurcation outflow (in/out)
    global_bifurcation_outflow_ptr,            # *f64: Global bifurcation outflow
    num_bifurcation_paths: tl.constexpr,                    # Total number of bifurcation paths
    num_bifurcation_levels: tl.constexpr,       # int: Number of bifurcation levels
    BLOCK_SIZE: tl.constexpr,                    # Block size
    num_catchments: tl.constexpr,
):
    _ = num_catchments
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < num_bifurcation_paths
    
    # Load indices
    # Topology is never batched
    bifurcation_catchment_idx = tl.load(bifurcation_catchment_idx_ptr + offs, mask=mask, other=0)
    bifurcation_downstream_idx = tl.load(bifurcation_downstream_idx_ptr + offs, mask=mask, other=0)
    # Load limit rate
    limit_rate = tl.load(limit_rate_ptr + bifurcation_catchment_idx, mask=mask, other=1.0)
    limit_rate_downstream = tl.load(limit_rate_ptr + bifurcation_downstream_idx, mask=mask, other=1.0)
    raw_sum_bifurcation_outflow = tl.zeros_like(limit_rate)

    need_scale = mask & ((limit_rate != 1.0) | (limit_rate_downstream != 1.0))
    any_scale = tl.sum(need_scale.to(tl.int32), 0) > 0
    for level in tl.static_range(num_bifurcation_levels):
        level_idx = offs * num_bifurcation_levels + level
        raw_bifurcation_outflow = tl.load(
            bifurcation_outflow_ptr + level_idx, mask=mask,
        )
        raw_sum_bifurcation_outflow += raw_bifurcation_outflow
        if any_scale:
            updated_bifurcation_outflow = tl.where(
                raw_bifurcation_outflow >= 0.0,
                raw_bifurcation_outflow * limit_rate,
                raw_bifurcation_outflow * limit_rate_downstream,
            )
            tl.store(bifurcation_outflow_ptr + level_idx, updated_bifurcation_outflow, mask=need_scale)

    net_bifurcation_outflow = tl.where(
        raw_sum_bifurcation_outflow >= 0.0,
        raw_sum_bifurcation_outflow * limit_rate,
        raw_sum_bifurcation_outflow * limit_rate_downstream,
    )
    nz_net = mask & (net_bifurcation_outflow != 0.0)
    tl.atomic_add(global_bifurcation_outflow_ptr + bifurcation_catchment_idx, net_bifurcation_outflow, mask=nz_net, sem="relaxed")
    tl.atomic_add(global_bifurcation_outflow_ptr + bifurcation_downstream_idx, -net_bifurcation_outflow, mask=nz_net, sem="relaxed")


@triton.jit
def compute_bifurcation_outflow_batched_kernel(
    # Indices and configuration
    bifurcation_catchment_idx_ptr,                          # *i32: Catchment indices
    bifurcation_downstream_idx_ptr,                         # *i32: Downstream indices
    bifurcation_manning_ptr,                    # *f32: Bifurcation Manning coefficient
    bifurcation_outflow_ptr,                    # *f32: Bifurcation outflow (in/out)
    bifurcation_width_ptr,                      # *f32: Bifurcation width
    bifurcation_length_ptr,                     # *f32: Bifurcation length
    bifurcation_elevation_ptr,                  # *f32: Bifurcation elevation
    bifurcation_cross_section_depth_ptr,   # *f32: Bifurcation cross-section depth
    river_depth_ptr,                            # *f32: River depth
    river_bed_elevation_ptr,                    # *f32: River bed elevation
    river_storage_ptr,                          # *f64: River storage
    flood_storage_ptr,                          # *f64: Flood storage
    outgoing_storage_ptr,                       # *f64: Outgoing storage (in/out)
    gravity: tl.constexpr,                      # f32: Gravity constant
    time_step_ptr,                                  # *f32: Time step
    num_bifurcation_paths: tl.constexpr,        # Total number of bifurcation paths
    num_bifurcation_levels: tl.constexpr,       # int: Number of bifurcation levels    
    ensemble_size: tl.constexpr,
    batched_is_dam_related: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,                    # Block size
    num_catchments: tl.constexpr,               # Need this for stride of catchment arrays
    # Batch flags
    batched_bifurcation_manning: tl.constexpr,
    batched_bifurcation_width: tl.constexpr,
    batched_bifurcation_length: tl.constexpr,
    batched_bifurcation_elevation: tl.constexpr,
    batched_river_bed_elevation: tl.constexpr,
    is_dam_related_ptr=None,                    # *bool: dam-related catchment mask
    HAS_RESERVOIR: tl.constexpr = False,        # whether the reservoir module is active
):
    pid_x = tl.program_id(0)
    idx = pid_x * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    
    # Calculate member and path indices
    member_index = idx // num_bifurcation_paths
    offs = idx % num_bifurcation_paths
    
    mask = idx < (num_bifurcation_paths * ensemble_size)
    time_step = tl.load(time_step_ptr)
    
    member_offset_paths = member_index * num_bifurcation_paths
    member_offset_catchments = member_index * num_catchments
    member_offset_levels = member_index * num_bifurcation_paths * num_bifurcation_levels
    
    # Load indices
    # Topology is never batched
    bifurcation_catchment_idx = tl.load(bifurcation_catchment_idx_ptr + offs, mask=mask, other=0)
    bifurcation_downstream_idx = tl.load(bifurcation_downstream_idx_ptr + offs, mask=mask, other=0)

    # Reservoir operation closes paths whose upstream or downstream cell is dam-related.
    if HAS_RESERVOIR:
        bifurcation_closed = (
            tl.load(is_dam_related_ptr + (member_offset_catchments if batched_is_dam_related else 0) + bifurcation_catchment_idx, mask=mask, other=0) != 0
        ) | (tl.load(is_dam_related_ptr + (member_offset_catchments if batched_is_dam_related else 0) + bifurcation_downstream_idx, mask=mask, other=0) != 0)
    
    # Load bifurcation properties
    bifurcation_length = tl.load(bifurcation_length_ptr + (member_offset_paths if batched_bifurcation_length else 0) + offs, mask=mask, other=0.0)
    
    # Derive diagnostics from this member's source fields.
    catchment_cell = member_offset_catchments + bifurcation_catchment_idx
    downstream_cell = member_offset_catchments + bifurcation_downstream_idx
    catchment_bed_idx = (
        catchment_cell if batched_river_bed_elevation else bifurcation_catchment_idx
    )
    downstream_bed_idx = (
        downstream_cell if batched_river_bed_elevation else bifurcation_downstream_idx
    )
    # D2SFCELV = D2RIVDPH + D2RIVELV, with D2RIVELV = D2ELEVTN - D2RIVHGT
    # precomputed as river_bed_elevation.
    bifurcation_water_surface_elevation = (
        tl.load(river_depth_ptr + catchment_cell, mask=mask, other=0.0)
        + tl.load(river_bed_elevation_ptr + catchment_bed_idx, mask=mask, other=0.0)
    )
    bifurcation_water_surface_elevation_downstream = (
        tl.load(river_depth_ptr + downstream_cell, mask=mask, other=0.0)
        + tl.load(river_bed_elevation_ptr + downstream_bed_idx, mask=mask, other=0.0)
    )
    max_bifurcation_water_surface_elevation = tl.maximum(bifurcation_water_surface_elevation, bifurcation_water_surface_elevation_downstream)

    # Bifurcation slope (clamped similarly to flood slope)
    bifurcation_slope = hm.divide(bifurcation_water_surface_elevation - bifurcation_water_surface_elevation_downstream, bifurcation_length)
    bifurcation_slope = hm.clamp(bifurcation_slope, -ROUTING_SLOPE_LIMIT, ROUTING_SLOPE_LIMIT)

    sum_bifurcation_outflow = tl.zeros_like(bifurcation_length)
    
    # Base offsets for level-dependent arrays
    manning_base = (member_offset_levels if batched_bifurcation_manning else 0)
    width_base = (member_offset_levels if batched_bifurcation_width else 0)
    elevation_base = (member_offset_levels if batched_bifurcation_elevation else 0)
    
    for level in tl.static_range(num_bifurcation_levels):
        level_idx = offs * num_bifurcation_levels + level
        bifurcation_elevation = tl.load(bifurcation_elevation_ptr + elevation_base + level_idx, mask=mask, other=0.0)
        if HAS_RESERVOIR:
            bifurcation_elevation = tl.where(
                bifurcation_closed, DISABLED_BIFURCATION_ELEVATION, bifurcation_elevation
            )
        # Calculate bifurcation cross-section depth
        updated_bifurcation_cross_section_depth = tl.maximum(max_bifurcation_water_surface_elevation - bifurcation_elevation, 0.0)
        csd_active = mask & (updated_bifurcation_cross_section_depth > 0.0)
        updated_bifurcation_outflow = tl.zeros_like(bifurcation_length)
        if tl.sum(csd_active.to(tl.int32), 0) > 0:
            bifurcation_cross_section_depth = tl.load(
                bifurcation_cross_section_depth_ptr + member_offset_levels + level_idx,
                mask=csd_active,
                other=0.0,
            )
            # Calculate semi-implicit flow depth for bifurcation
            bifurcation_semi_implicit_flow_depth = hm.sqrt(
                updated_bifurcation_cross_section_depth
                * hm.at_least(bifurcation_cross_section_depth, 0.01)
            )
            bifurcation_condition = bifurcation_semi_implicit_flow_depth > hm.constant(1e-5, bifurcation_semi_implicit_flow_depth)
            active_flow = mask & bifurcation_condition
            if tl.sum(active_flow.to(tl.int32), 0) > 0:
                bifurcation_manning = tl.load(bifurcation_manning_ptr + manning_base + level_idx, mask=active_flow, other=0.0)
                bifurcation_width = tl.load(bifurcation_width_ptr + width_base + level_idx, mask=active_flow, other=1.0)
                bifurcation_outflow = tl.load(bifurcation_outflow_ptr + member_offset_levels + level_idx, mask=active_flow, other=0.0)

                unit_bifurcation_outflow = hm.divide(bifurcation_outflow, bifurcation_width)
                numerator = bifurcation_width * (
                    unit_bifurcation_outflow + gravity * time_step 
                    * bifurcation_semi_implicit_flow_depth * bifurcation_slope
                )
                denominator = 1.0 + gravity * time_step * (bifurcation_manning * bifurcation_manning) * tl.abs(unit_bifurcation_outflow) \
                            * hm.divide(1.0, bifurcation_semi_implicit_flow_depth * bifurcation_semi_implicit_flow_depth * hm.cbrt(bifurcation_semi_implicit_flow_depth))
                updated_bifurcation_outflow = tl.where(
                    bifurcation_condition, hm.divide(numerator, denominator), 0.0
                )
        sum_bifurcation_outflow += updated_bifurcation_outflow
        tl.store(bifurcation_cross_section_depth_ptr + member_offset_levels + level_idx, updated_bifurcation_cross_section_depth, mask=mask)
        tl.store(bifurcation_outflow_ptr + member_offset_levels + level_idx, updated_bifurcation_outflow, mask=mask)
    # v4.23 storage-change limiter; load storages and rescale levels only when needed.
    active_path = mask & (sum_bifurcation_outflow != 0.0)
    if tl.sum(active_path.to(tl.int32), 0) > 0:
        bifurcation_total_storage = hm.to_compute(
            tl.load(river_storage_ptr + catchment_cell, mask=active_path, other=0.0)
            + tl.load(flood_storage_ptr + catchment_cell, mask=active_path, other=0.0),
            bifurcation_length,
        )
        bifurcation_total_storage_downstream = hm.to_compute(
            tl.load(river_storage_ptr + downstream_cell, mask=active_path, other=0.0)
            + tl.load(flood_storage_ptr + downstream_cell, mask=active_path, other=0.0),
            bifurcation_length,
        )
        limit_rate = tl.where(
            active_path,
            hm.at_most(hm.divide(BACKFLOW_STORAGE_FRACTION * tl.minimum(bifurcation_total_storage, bifurcation_total_storage_downstream), tl.abs(sum_bifurcation_outflow) * time_step), 1.0),
            1.0,
        )
        sum_bifurcation_outflow *= limit_rate
        if tl.sum((active_path & (limit_rate < 1.0)).to(tl.int32), 0) > 0:
            for level in tl.static_range(num_bifurcation_levels):
                level_idx = offs * num_bifurcation_levels + level
                updated_bifurcation_outflow = tl.load(bifurcation_outflow_ptr + member_offset_levels + level_idx, mask=mask)
                updated_bifurcation_outflow *= limit_rate
                tl.store(bifurcation_outflow_ptr + member_offset_levels + level_idx, updated_bifurcation_outflow, mask=mask)

        # P2STOOUT flows, multiplied by the step in compute_inflow.
        pos_flow = tl.maximum(sum_bifurcation_outflow, 0.0)
        neg_flow = tl.minimum(sum_bifurcation_outflow, 0.0)
        tl.atomic_add(outgoing_storage_ptr + member_offset_catchments + bifurcation_catchment_idx, pos_flow, mask=mask & (pos_flow > 0.0), sem="relaxed")
        tl.atomic_add(outgoing_storage_ptr + member_offset_catchments + bifurcation_downstream_idx, -neg_flow, mask=mask & (neg_flow < 0.0), sem="relaxed")


@triton.jit
def compute_bifurcation_inflow_batched_kernel(
    # Indices and configuration
    bifurcation_catchment_idx_ptr,                          # *i32: Catchment indices
    bifurcation_downstream_idx_ptr,                         # *i32: Downstream indices
    limit_rate_ptr,                             # *f32: Limit rate
    bifurcation_outflow_ptr,                    # *f32: Bifurcation outflow (in/out)
    global_bifurcation_outflow_ptr,            # *f64: Global bifurcation outflow
    num_bifurcation_paths: tl.constexpr,                    # Total number of bifurcation paths
    num_bifurcation_levels: tl.constexpr,       # int: Number of bifurcation levels
    ensemble_size: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,                     # Block size
    num_catchments: tl.constexpr,
):
    pid_x = tl.program_id(0)
    idx = pid_x * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    
    # Calculate member and path indices
    member_index = idx // num_bifurcation_paths
    offs = idx % num_bifurcation_paths
    
    mask = idx < (num_bifurcation_paths * ensemble_size)
    
    member_offset_catchments = member_index * num_catchments
    member_offset_levels = member_index * num_bifurcation_paths * num_bifurcation_levels
    
    # Load indices
    # Topology is never batched
    bifurcation_catchment_idx = tl.load(bifurcation_catchment_idx_ptr + offs, mask=mask, other=0)
    bifurcation_downstream_idx = tl.load(bifurcation_downstream_idx_ptr + offs, mask=mask, other=0)
    
    # Load limit rate
    limit_rate = tl.load(limit_rate_ptr + member_offset_catchments + bifurcation_catchment_idx, mask=mask, other=1.0)
    limit_rate_downstream = tl.load(limit_rate_ptr + member_offset_catchments + bifurcation_downstream_idx, mask=mask, other=1.0)
    raw_sum_bifurcation_outflow = tl.zeros_like(limit_rate)

    need_scale = mask & ((limit_rate != 1.0) | (limit_rate_downstream != 1.0))
    any_scale = tl.sum(need_scale.to(tl.int32), 0) > 0
    for level in tl.static_range(num_bifurcation_levels):
        level_idx = offs * num_bifurcation_levels + level
        raw_bifurcation_outflow = tl.load(
            bifurcation_outflow_ptr + member_offset_levels + level_idx,
            mask=mask,
        )
        raw_sum_bifurcation_outflow += raw_bifurcation_outflow
        if any_scale:
            updated_bifurcation_outflow = tl.where(
                raw_bifurcation_outflow >= 0.0,
                raw_bifurcation_outflow * limit_rate,
                raw_bifurcation_outflow * limit_rate_downstream,
            )
            tl.store(bifurcation_outflow_ptr + member_offset_levels + level_idx, updated_bifurcation_outflow, mask=need_scale)

    net_bifurcation_outflow = tl.where(
        raw_sum_bifurcation_outflow >= 0.0,
        raw_sum_bifurcation_outflow * limit_rate,
        raw_sum_bifurcation_outflow * limit_rate_downstream,
    )
    nz_net = mask & (net_bifurcation_outflow != 0.0)
    tl.atomic_add(global_bifurcation_outflow_ptr + member_offset_catchments + bifurcation_catchment_idx, net_bifurcation_outflow, mask=nz_net, sem="relaxed")
    tl.atomic_add(global_bifurcation_outflow_ptr + member_offset_catchments + bifurcation_downstream_idx, -net_bifurcation_outflow, mask=nz_net, sem="relaxed")
