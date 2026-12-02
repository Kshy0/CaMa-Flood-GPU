# LICENSE HEADER MANAGED BY add-license-header
# Copyright (c) 2025 Shengyu Kang (Wuhan University)
# Licensed under the Apache License, Version 2.0
# http://www.apache.org/licenses/LICENSE-2.0
#

import triton
import triton.language as tl
from hydroforge.kernels import triton_math as hm


@triton.jit
def update_storage_inline(
    river_storage, flood_storage, protected_storage,
    river_inflow, flood_inflow, river_outflow, flood_outflow,
    bifurcation_outflow, runoff, inflow, flood_fraction, time_step,
    HAS_BIFURCATION: tl.constexpr,
    HAS_INFLOW: tl.constexpr,
    HAS_LEVEE: tl.constexpr,
):
    """CALC_STONXT; returns PSTOALL, the total storage the stage splits.

    Runoff splits by the previous stage's flood fraction; prescribed inflow
    (LUPSINF) joins the river part. Negative runoff may leave a negative total.
    """
    storage_dtype = river_storage.dtype
    river = (
        river_storage + (river_inflow * time_step).to(storage_dtype)
        - (river_outflow * time_step).to(storage_dtype)
    )
    flood = flood_storage + tl.where(river < 0.0, river, 0.0)
    river = tl.maximum(river, 0.0)
    flood = (
        flood + (flood_inflow * time_step).to(storage_dtype)
        - (flood_outflow * time_step).to(storage_dtype)
    )
    if HAS_BIFURCATION:
        flood = flood - (bifurcation_outflow * time_step).to(storage_dtype)
    river = tl.where(flood < 0.0, tl.maximum(river + flood, 0.0), river)
    flood = tl.maximum(flood, 0.0)
    river_runoff = runoff * (1.0 - flood_fraction) * time_step
    if HAS_INFLOW:
        river_runoff = river_runoff + inflow * time_step
    river = river + river_runoff.to(storage_dtype)
    flood = flood + (runoff * flood_fraction * time_step).to(storage_dtype)
    total = river + flood
    if HAS_LEVEE:
        total = total + protected_storage
    return total


# -----------------------------------------------------------------------------
# Kernel: Compute flood stage, river/flood storage, depths, and flood fraction
# -----------------------------------------------------------------------------
@triton.jit
def compute_flood_stage_kernel(
    # Storage update pointers
    river_inflow_ptr,            # *f64: River inflow (in)
    flood_inflow_ptr,            # *f64: Flood inflow (in)
    river_outflow_ptr,           # *f32: River outflow
    flood_outflow_ptr,           # *f32: Flood outflow
    global_bifurcation_outflow_ptr, # *f64: Global bifurcation outflow
    runoff_ptr,                  # *f32: External runoff
    inflow_ptr,                  # *f32: Compact prescribed inflow
    catchment_inflow_idx_ptr,    # *i32: Catchment -> inflow gauge index
    time_step_ptr,                   # *f32: Time step
    # Storage and output pointers
    outgoing_storage_ptr,           # *f64: outgoing storage (out, return to zero)
    river_storage_ptr,           # *f64: River storage (in/out)
    flood_storage_ptr,           # *f64: Flood storage (in/out)
    protected_storage_ptr,       # *f64: Protected storage (in/out)
    total_storage_ptr,           # *f64: Final total storage (optional out)
    river_depth_ptr,             # *f32: River depth (out)
    flood_depth_ptr,             # *f32: Flood depth (out)
    protected_depth_ptr,         # *f32: Protected depth (out)
    flood_fraction_ptr,          # *f32: Flood fraction (in/out)
    # Reference/lookup table pointers
    river_height_ptr,            # *f32: River height
    flood_depth_table_soa_ptr,   # *f32: Level-major lookup table (num_flood_levels, num_catchments)
    catchment_area_ptr,         # *f32: Catchment area
    river_width_ptr,             # *f32: River width
    river_length_ptr,            # *f32: River length
    # Constants
    num_catchments: tl.constexpr,
    num_flood_levels: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    HAS_BIFURCATION: tl.constexpr = True,   # whether bifurcation module is active
    HAS_INFLOW: tl.constexpr = False,
    HAS_LEVEE: tl.constexpr = False,
    HAS_TOTAL_STORAGE_OUTPUT: tl.constexpr = False,
):
    # --- Block and lane indexing ---
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < num_catchments
    time_step = tl.load(time_step_ptr)

    # ---- 1. Storage update ----
    river_storage = tl.load(river_storage_ptr + offs, mask=mask, other=0.0)
    flood_storage = tl.load(flood_storage_ptr + offs, mask=mask, other=0.0)
    protected_storage = tl.zeros_like(flood_storage)
    if HAS_LEVEE:
        protected_storage = tl.load(
            protected_storage_ptr + offs, mask=mask, other=0.0,
        )
    river_inflow = tl.load(river_inflow_ptr + offs, mask=mask, other=0.0)
    flood_inflow = tl.load(flood_inflow_ptr + offs, mask=mask, other=0.0)
    river_outflow = tl.load(river_outflow_ptr + offs, mask=mask, other=0.0)
    flood_outflow = tl.load(flood_outflow_ptr + offs, mask=mask, other=0.0)
    if HAS_BIFURCATION:
        global_bifurcation_outflow = tl.load(global_bifurcation_outflow_ptr + offs, mask=mask, other=0.0)
    runoff = tl.load(runoff_ptr + offs, mask=mask, other=0.0)
    inflow = tl.zeros_like(river_outflow)
    if HAS_INFLOW:
        inflow_idx = tl.load(catchment_inflow_idx_ptr + offs, mask=mask, other=-1)
        inflow = tl.load(
            inflow_ptr + inflow_idx,
            mask=mask & (inflow_idx >= 0), other=0.0,
        )

    river_inflow = hm.to_compute(river_inflow, river_outflow)
    flood_inflow = hm.to_compute(flood_inflow, river_outflow)
    if HAS_BIFURCATION:
        global_bifurcation_outflow = hm.to_compute(global_bifurcation_outflow, river_outflow)

    total_storage_hp = update_storage_inline(
        river_storage, flood_storage, protected_storage,
        river_inflow, flood_inflow, river_outflow, flood_outflow,
        global_bifurcation_outflow if HAS_BIFURCATION else tl.zeros_like(river_outflow),
        runoff, inflow, tl.load(flood_fraction_ptr + offs, mask=mask, other=0.0),
        time_step, HAS_BIFURCATION, HAS_INFLOW, HAS_LEVEE,
    )

    total_storage = hm.to_compute(total_storage_hp, river_outflow)
    stage_total = total_storage if HAS_LEVEE else total_storage_hp

    # ---- 2. Flood stage computation ----
    river_height        = tl.load(river_height_ptr        + offs, mask=mask)
    river_width         = tl.load(river_width_ptr         + offs, mask=mask)
    river_length        = tl.load(river_length_ptr        + offs, mask=mask)
    
    river_max_storage = river_length * river_width * river_height

    # Determine flood level by scanning the storage table in FP32 (monotone
    # under round-to-nearest-even); any exact FP32 tie across all 11 levels
    # triggers one single post-loop FP64 tie-breaker pass (bit-exact, 0 in-loop barriers).
    is_wet = total_storage > river_max_storage
    if not HAS_LEVEE and stage_total.dtype != total_storage.dtype:
        any_tie = mask & (total_storage == river_max_storage)
        any_work = mask & (is_wet | any_tie)
    else:
        any_work = mask & is_wet
    if num_catchments < 1024 or tl.sum(any_work.to(tl.int32), 0) > 0:
        catchment_area = tl.load(catchment_area_ptr + offs, mask=any_work, other=1.0)
        catchment_width = hm.divide(catchment_area, river_length)
        width_increment = hm.divide(catchment_width, num_flood_levels)
        level = tl.where(is_wet, 0, -1)
    
        S_accum = river_max_storage
        prev_H = 0.0
        prev_W = river_width
    
        prev_total_storage = river_max_storage
        prev_flood_depth = 0.0
        next_flood_depth = 0.0
    
        for i in tl.static_range(num_flood_levels):
            H_curr = tl.load(flood_depth_table_soa_ptr + i * num_catchments + offs, mask=any_work, other=0.0)
            W_curr = river_width + (i + 1) * width_increment
            dS = river_length * 0.5 * (prev_W + W_curr) * (H_curr - prev_H)
            S_curr = S_accum + dS
        
            next_flood_depth = tl.where(level == i, H_curr, next_flood_depth)
        
            is_above = total_storage > S_curr
            if not HAS_LEVEE and stage_total.dtype != total_storage.dtype:
                any_tie = any_tie | (any_work & (total_storage == S_curr))
            level += tl.where(is_above, 1, 0)
            prev_total_storage = tl.where(is_above, S_curr, prev_total_storage)
            prev_flood_depth = tl.where(is_above, H_curr, prev_flood_depth)

            S_accum = S_curr
            prev_H = H_curr
            prev_W = W_curr

        if not HAS_LEVEE and stage_total.dtype != total_storage.dtype:
            if tl.sum(any_tie.to(tl.int32), 0) > 0:
                level = tl.where(stage_total > river_max_storage, 0, -1)
                S_accum = river_max_storage
                prev_H = 0.0
                prev_W = river_width
                prev_total_storage = river_max_storage
                prev_flood_depth = 0.0
                next_flood_depth = 0.0
                for i in tl.static_range(num_flood_levels):
                    H_curr = tl.load(flood_depth_table_soa_ptr + i * num_catchments + offs, mask=any_work, other=0.0)
                    W_curr = river_width + (i + 1) * width_increment
                    dS = river_length * 0.5 * (prev_W + W_curr) * (H_curr - prev_H)
                    S_curr = S_accum + dS
                    next_flood_depth = tl.where(level == i, H_curr, next_flood_depth)
                    is_above = stage_total > S_curr
                    level += tl.where(is_above, 1, 0)
                    prev_total_storage = tl.where(is_above, S_curr, prev_total_storage)
                    prev_flood_depth = tl.where(is_above, H_curr, prev_flood_depth)
                    S_accum = S_curr
                    prev_H = H_curr
                    prev_W = W_curr

        no_flood_cond = level < 0
        level = tl.maximum(level, 0)
    
        prev_total_width = river_width + level * width_increment

        flood_grad = tl.where(
            level == num_flood_levels,
            0.0,
            hm.divide(next_flood_depth - prev_flood_depth, width_increment)
        )

        diff_width = hm.sqrt(
            prev_total_width * prev_total_width +
            hm.divide(2.0 * (total_storage - prev_total_storage), flood_grad * river_length)
        ) - prev_total_width
        flood_depth_if_mid = prev_flood_depth + diff_width * flood_grad
        flood_depth_if_top = prev_flood_depth + hm.divide(total_storage - prev_total_storage, prev_total_width * river_length)

        flood_depth = tl.where(
            no_flood_cond, 0.0,
            tl.where(level == num_flood_levels, flood_depth_if_top, flood_depth_if_mid)
        )

        river_capacity = river_max_storage + river_length * river_width * flood_depth
        river_capacity_hp = river_capacity.to(total_storage_hp.dtype)
        if not HAS_LEVEE:
            river_capacity_hp = tl.minimum(river_capacity_hp, total_storage_hp)
        river_storage_final_hp = tl.where(
            no_flood_cond, total_storage_hp, river_capacity_hp,
        )
        river_storage_final = hm.to_compute(
            river_storage_final_hp, river_outflow,
        )
        river_depth = tl.maximum(hm.divide(hm.divide(river_storage_final, river_length), river_width), 0.0)


        flood_fraction_mid = tl.clamp(hm.divide((prev_total_width + diff_width - river_width) * river_length, catchment_area), 0.0, 1.0)
        flood_fraction = tl.where(
            no_flood_cond, 0.0,
            tl.where(level == num_flood_levels, 1.0, flood_fraction_mid)
        )

    else:
        river_storage_final_hp = total_storage_hp
        river_storage_final = total_storage
        river_depth = tl.maximum(hm.divide(hm.divide(river_storage_final, river_length), river_width), 0.0)
        flood_depth = tl.zeros_like(river_width)
        flood_fraction = tl.zeros_like(river_width)

    flood_storage_final_hp = tl.maximum(
        total_storage_hp - river_storage_final_hp, 0.0,
    )

    # Return to zero
    tl.store(outgoing_storage_ptr + offs, 0.0, mask=mask)

    # Store outputs (in-place update)
    tl.store(river_storage_ptr + offs, river_storage_final_hp, mask=mask)
    tl.store(flood_storage_ptr + offs, flood_storage_final_hp, mask=mask)
    if HAS_TOTAL_STORAGE_OUTPUT:
        tl.store(total_storage_ptr + offs, total_storage_hp, mask=mask)
    if HAS_LEVEE:
        tl.store(protected_storage_ptr + offs, 0.0, mask=mask)
    tl.store(river_depth_ptr      + offs, river_depth, mask=mask)
    tl.store(flood_depth_ptr      + offs, flood_depth, mask=mask)
    if HAS_LEVEE:
        tl.store(protected_depth_ptr + offs, tl.zeros_like(flood_depth), mask=mask)
    tl.store(flood_fraction_ptr   + offs, flood_fraction, mask=mask)
    

@triton.jit
def compute_flood_stage_log_kernel(
    # Storage update pointers
    river_inflow_ptr,            # *f64: River inflow (in)
    flood_inflow_ptr,            # *f64: Flood inflow (in)
    river_outflow_ptr,           # *f32: River outflow
    flood_outflow_ptr,           # *f32: Flood outflow
    global_bifurcation_outflow_ptr,  # *f64: Global bifurcation outflow
    runoff_ptr,                  # *f32: External runoff
    inflow_ptr,
    catchment_inflow_idx_ptr,
    time_step_ptr,                   # *f32: Time step
    # Storage and output pointers
    outgoing_storage_ptr,           # *f64: outgoing storage (out, return to zero)
    river_storage_ptr,           # *f64: River storage (in/out)
    flood_storage_ptr,           # *f64: Flood storage (in/out)
    protected_storage_ptr,       # *f64: Protected storage (in/out)
    total_storage_ptr,           # *f64: Final total storage (optional out)
    river_depth_ptr,             # *f32: River depth (out)
    flood_depth_ptr,             # *f32: Flood depth (out)
    protected_depth_ptr,         # *f32: Protected depth (out)
    flood_fraction_ptr,          # *f32: Flood fraction (in/out)
    # Reference/lookup table pointers
    river_height_ptr,            # *f32: River height
    flood_depth_table_soa_ptr,   # *f32: Level-major lookup table (num_flood_levels, num_catchments)
    catchment_area_ptr,         # *f32: Catchment area
    river_width_ptr,             # *f32: River width
    river_length_ptr,            # *f32: River length
    is_levee_ptr,                # *bool: Boolean mask for catchments governed by levee physics
    total_storage_pre_sum_ptr,
    total_storage_next_sum_ptr,
    total_storage_new_sum_ptr,
    total_inflow_sum_ptr,
    total_outflow_sum_ptr,
    total_storage_stage_sum_ptr,
    river_storage_sum_ptr,
    flood_storage_sum_ptr,
    flood_area_sum_ptr,
    total_inflow_error_sum_ptr,
    total_stage_error_sum_ptr,
    # Constants
    current_step_ptr,
    num_catchments: tl.constexpr,
    num_flood_levels: tl.constexpr,
    BLOCK_SIZE: tl.constexpr = 128,
    HAS_BIFURCATION: tl.constexpr = True,   # whether bifurcation module is active
    HAS_LEVEE: tl.constexpr = False,
    HAS_INFLOW: tl.constexpr = False,
    HAS_TOTAL_STORAGE_OUTPUT: tl.constexpr = False,
):
    # --- Block and lane indexing ---
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < num_catchments
    time_step = tl.load(time_step_ptr)
    current_step = tl.load(current_step_ptr)

    if HAS_LEVEE:
        is_levee = tl.load(is_levee_ptr + offs, mask=mask, other=True)
        non_levee = mask & (~is_levee)
    else:
        non_levee = mask

    # ---- 1. Storage update ----
    river_storage = tl.load(river_storage_ptr + offs, mask=mask, other=0.0)
    flood_storage = tl.load(flood_storage_ptr + offs, mask=mask, other=0.0)
    protected_storage = tl.zeros_like(flood_storage)
    if HAS_LEVEE:
        protected_storage = tl.load(
            protected_storage_ptr + offs, mask=mask, other=0.0,
        )
    river_inflow = tl.load(river_inflow_ptr + offs, mask=mask, other=0.0)
    flood_inflow = tl.load(flood_inflow_ptr + offs, mask=mask, other=0.0)
    river_outflow = tl.load(river_outflow_ptr + offs, mask=mask, other=0.0)
    flood_outflow = tl.load(flood_outflow_ptr + offs, mask=mask, other=0.0)
    runoff = tl.load(runoff_ptr + offs, mask=mask, other=0.0)
    inflow = tl.zeros_like(river_outflow)
    if HAS_INFLOW:
        inflow_idx = tl.load(catchment_inflow_idx_ptr + offs, mask=mask, other=-1)
        inflow = tl.load(
            inflow_ptr + inflow_idx,
            mask=mask & (inflow_idx >= 0), other=0.0,
        )
    if HAS_BIFURCATION:
        global_bifurcation_outflow = tl.load(global_bifurcation_outflow_ptr + offs, mask=mask, other=0.0)
    total_stage_pre = river_storage + flood_storage + protected_storage

    river_inflow = hm.to_compute(river_inflow, river_outflow)
    flood_inflow = hm.to_compute(flood_inflow, river_outflow)
    if HAS_BIFURCATION:
        global_bifurcation_outflow = hm.to_compute(global_bifurcation_outflow, river_outflow)

    total_storage_hp = update_storage_inline(
        river_storage, flood_storage, protected_storage,
        river_inflow, flood_inflow, river_outflow, flood_outflow,
        global_bifurcation_outflow if HAS_BIFURCATION else tl.zeros_like(river_outflow),
        runoff, inflow, tl.load(flood_fraction_ptr + offs, mask=mask, other=0.0),
        time_step, HAS_BIFURCATION, HAS_INFLOW, HAS_LEVEE,
    )
    sum_dtype = total_storage_pre_sum_ptr.dtype.element_ty
    v_pre = tl.where(mask, total_stage_pre.to(sum_dtype) * 1e-9, 0.0)
    v_nxt = tl.where(mask, total_storage_hp.to(sum_dtype) * 1e-9, 0.0)
    v_inf = tl.where(mask, ((river_inflow + flood_inflow + inflow) * time_step).to(sum_dtype) * 1e-9, 0.0)
    v_out = tl.where(mask, ((river_outflow + flood_outflow) * time_step).to(sum_dtype) * 1e-9, 0.0)
    v_ier = tl.where(
        mask,
        (
            total_stage_pre
            - total_storage_hp
            + (
                river_inflow
                + flood_inflow
                + runoff
                + inflow
                - river_outflow
                - flood_outflow
                - (global_bifurcation_outflow if HAS_BIFURCATION else 0.0)
            )
            * time_step
        ).to(sum_dtype)
        * 1e-9,
        0.0,
    )
    col8 = tl.arange(0, 8)
    c2d = col8[None, :]
    mat_a = tl.where(
        c2d == 0, v_pre[:, None],
        tl.where(
            (c2d == 1) | (c2d == 2), v_nxt[:, None],
            tl.where(
                c2d == 3, v_inf[:, None],
                tl.where(
                    c2d == 4, v_out[:, None],
                    tl.where(c2d == 5, v_ier[:, None], 0.0),
                ),
            ),
        ),
    )
    sums_a = tl.sum(mat_a, axis=0)
    ptrs_a = tl.where(
        col8 == 0, total_storage_pre_sum_ptr + current_step,
        tl.where(
            col8 == 1, total_storage_next_sum_ptr + current_step,
            tl.where(
                col8 == 2, total_storage_new_sum_ptr + current_step,
                tl.where(
                    col8 == 3, total_inflow_sum_ptr + current_step,
                    tl.where(
                        col8 == 4, total_outflow_sum_ptr + current_step,
                        total_inflow_error_sum_ptr + current_step,
                    ),
                ),
            ),
        ),
    )
    tl.atomic_add(ptrs_a, sums_a, mask=(col8 < 6) & (sums_a != 0.0), sem="relaxed")

    total_storage = hm.to_compute(total_storage_hp, river_outflow)
    stage_total = total_storage if HAS_LEVEE else total_storage_hp

    # ---- 2. Flood stage computation ----
    river_height = tl.load(river_height_ptr + offs, mask=mask, other=0.0)
    river_width = tl.load(river_width_ptr + offs, mask=mask, other=1.0)
    river_length = tl.load(river_length_ptr + offs, mask=mask, other=1.0)
    
    river_max_storage = river_length * river_width * river_height

    # Determine flood level by scanning the storage table in FP32 with single FP64 tie-breaker.
    is_wet = total_storage > river_max_storage
    if not HAS_LEVEE and stage_total.dtype != total_storage.dtype:
        any_tie = mask & (total_storage == river_max_storage)
        any_work = mask & (is_wet | any_tie)
    else:
        any_work = mask & is_wet
    if num_catchments < 1024 or tl.sum(any_work.to(tl.int32), 0) > 0:
        catchment_area = tl.load(
            catchment_area_ptr + offs, mask=any_work, other=1.0,
        )
        catchment_width = hm.divide(catchment_area, river_length)
        width_increment = hm.divide(catchment_width, num_flood_levels)
        level = tl.where(is_wet, 0, -1)
    
        S_accum = river_max_storage
        prev_H = 0.0
        prev_W = river_width
    
        prev_total_storage = river_max_storage
        prev_flood_depth = 0.0
        next_flood_depth = 0.0
    
        for i in tl.static_range(num_flood_levels):
            H_curr = tl.load(
                flood_depth_table_soa_ptr + i * num_catchments + offs,
                mask=any_work,
                other=0.0,
            )
            W_curr = river_width + (i + 1) * width_increment
            dS = river_length * 0.5 * (prev_W + W_curr) * (H_curr - prev_H)
            S_curr = S_accum + dS
        
            next_flood_depth = tl.where(level == i, H_curr, next_flood_depth)
        
            is_above = total_storage > S_curr
            if not HAS_LEVEE and stage_total.dtype != total_storage.dtype:
                any_tie = any_tie | (any_work & (total_storage == S_curr))
            level += tl.where(is_above, 1, 0)
            prev_total_storage = tl.where(is_above, S_curr, prev_total_storage)
            prev_flood_depth = tl.where(is_above, H_curr, prev_flood_depth)

            S_accum = S_curr
            prev_H = H_curr
            prev_W = W_curr

        if not HAS_LEVEE and stage_total.dtype != total_storage.dtype:
            if tl.sum(any_tie.to(tl.int32), 0) > 0:
                level = tl.where(stage_total > river_max_storage, 0, -1)
                S_accum = river_max_storage
                prev_H = 0.0
                prev_W = river_width
                prev_total_storage = river_max_storage
                prev_flood_depth = 0.0
                next_flood_depth = 0.0
                for i in tl.static_range(num_flood_levels):
                    H_curr = tl.load(
                        flood_depth_table_soa_ptr + i * num_catchments + offs,
                        mask=any_work,
                        other=0.0,
                    )
                    W_curr = river_width + (i + 1) * width_increment
                    dS = river_length * 0.5 * (prev_W + W_curr) * (H_curr - prev_H)
                    S_curr = S_accum + dS
                    next_flood_depth = tl.where(level == i, H_curr, next_flood_depth)
                    is_above = stage_total > S_curr
                    level += tl.where(is_above, 1, 0)
                    prev_total_storage = tl.where(is_above, S_curr, prev_total_storage)
                    prev_flood_depth = tl.where(is_above, H_curr, prev_flood_depth)
                    S_accum = S_curr
                    prev_H = H_curr
                    prev_W = W_curr

        no_flood_cond = level < 0
        level = tl.maximum(level, 0)
    
        prev_total_width = river_width + level * width_increment

        flood_grad = tl.where(
            level == num_flood_levels,
            0.0,
            hm.divide(next_flood_depth - prev_flood_depth, width_increment)
        )
    
        diff_width = hm.sqrt(
            prev_total_width * prev_total_width +
            hm.divide(2.0 * (total_storage - prev_total_storage), flood_grad * river_length)
        ) - prev_total_width
        flood_depth_if_mid = prev_flood_depth + diff_width * flood_grad
        flood_depth_if_top = prev_flood_depth + hm.divide(total_storage - prev_total_storage, prev_total_width * river_length)

        flood_depth = tl.where(
            no_flood_cond, 0.0,
            tl.where(level == num_flood_levels, flood_depth_if_top, flood_depth_if_mid)
        )

        river_capacity = river_max_storage + river_length * river_width * flood_depth
        river_capacity_hp = river_capacity.to(total_storage_hp.dtype)
        if not HAS_LEVEE:
            river_capacity_hp = tl.minimum(river_capacity_hp, total_storage_hp)
        river_storage_final_hp = tl.where(
            no_flood_cond, total_storage_hp, river_capacity_hp,
        )
        river_storage_final = hm.to_compute(
            river_storage_final_hp, river_outflow,
        )
        river_depth = tl.maximum(hm.divide(hm.divide(river_storage_final, river_length), river_width), 0.0)

        flood_fraction_mid = tl.clamp(hm.divide((prev_total_width + diff_width - river_width) * river_length, catchment_area), 0.0, 1.0)
        flood_fraction = tl.where(
            no_flood_cond, 0.0,
            tl.where(level == num_flood_levels, 1.0, flood_fraction_mid)
        )
        flood_area = flood_fraction * catchment_area

    else:
        river_storage_final_hp = total_storage_hp
        river_storage_final = total_storage
        river_depth = tl.maximum(hm.divide(hm.divide(river_storage_final, river_length), river_width), 0.0)
        flood_depth = tl.zeros_like(river_width)
        flood_fraction = tl.zeros_like(river_width)
        flood_area = tl.zeros_like(river_width)

    flood_storage_final_hp = tl.maximum(
        total_storage_hp - river_storage_final_hp, 0.0,
    )
    flood_storage_final = hm.to_compute(
        flood_storage_final_hp, river_outflow,
    )

    # log (single 2D reduction + parallel warp-lane atomic_add)
    total_storage_stage_new = (
        river_storage_final_hp + flood_storage_final_hp
    )
    vb0 = tl.where(non_levee, total_storage_stage_new.to(sum_dtype) * 1e-9, 0.0)
    vb1 = tl.where(non_levee, river_storage_final.to(sum_dtype) * 1e-9, 0.0)
    vb2 = tl.where(non_levee, flood_storage_final.to(sum_dtype) * 1e-9, 0.0)
    vb3 = tl.where(non_levee, flood_area.to(sum_dtype) * 1e-9, 0.0)
    vb4 = tl.where(non_levee, ((total_storage_stage_new - total_storage_hp) * 1e-9).to(sum_dtype), 0.0)
    mat_b = tl.where(
        c2d == 0, vb0[:, None],
        tl.where(
            c2d == 1, vb1[:, None],
            tl.where(
                c2d == 2, vb2[:, None],
                tl.where(c2d == 3, vb3[:, None], tl.where(c2d == 4, vb4[:, None], 0.0)),
            ),
        ),
    )
    sums_b = tl.sum(mat_b, axis=0)
    ptrs_b = tl.where(
        col8 == 0, total_storage_stage_sum_ptr + current_step,
        tl.where(
            col8 == 1, river_storage_sum_ptr + current_step,
            tl.where(
                col8 == 2, flood_storage_sum_ptr + current_step,
                tl.where(col8 == 3, flood_area_sum_ptr + current_step, total_stage_error_sum_ptr + current_step),
            ),
        ),
    )
    tl.atomic_add(ptrs_b, sums_b, mask=(col8 < 5) & (sums_b != 0.0), sem="relaxed")
    # Return to zero
    tl.store(outgoing_storage_ptr + offs, 0.0, mask=mask)

    # Store outputs (in-place update)
    tl.store(river_storage_ptr + offs, river_storage_final_hp, mask=mask)
    tl.store(flood_storage_ptr + offs, flood_storage_final_hp, mask=mask)
    if HAS_TOTAL_STORAGE_OUTPUT:
        tl.store(total_storage_ptr + offs, total_storage_hp, mask=mask)
    if HAS_LEVEE:
        tl.store(protected_storage_ptr + offs, 0.0, mask=mask)
    tl.store(river_depth_ptr      + offs, river_depth, mask=mask)
    tl.store(flood_depth_ptr      + offs, flood_depth, mask=mask)
    if HAS_LEVEE:
        tl.store(protected_depth_ptr + offs, tl.zeros_like(flood_depth), mask=mask)
    tl.store(flood_fraction_ptr   + offs, flood_fraction, mask=mask)


@triton.jit
def compute_flood_stage_batched_kernel(
    # Storage update pointers
    river_inflow_ptr,            # *f64: River inflow (in)
    flood_inflow_ptr,            # *f64: Flood inflow (in)
    river_outflow_ptr,           # *f32: River outflow
    flood_outflow_ptr,           # *f32: Flood outflow
    global_bifurcation_outflow_ptr, # *f64: Global bifurcation outflow
    runoff_ptr,                  # *f32: External runoff
    inflow_ptr,
    catchment_inflow_idx_ptr,
    time_step_ptr,                   # *f32: Time step
    # Storage and output pointers
    outgoing_storage_ptr,           # *f64: outgoing storage (out, return to zero)
    river_storage_ptr,           # *f64: River storage (in/out)
    flood_storage_ptr,           # *f64: Flood storage (in/out)
    protected_storage_ptr,       # *f64: Protected storage (in/out)
    total_storage_ptr,           # *f64: Final total storage (optional out)
    river_depth_ptr,             # *f32: River depth (out)
    flood_depth_ptr,             # *f32: Flood depth (out)
    protected_depth_ptr,         # *f32: Protected depth (out)
    flood_fraction_ptr,          # *f32: Flood fraction (in/out)
    # Reference/lookup table pointers
    river_height_ptr,            # *f32: River height
    flood_depth_table_soa_ptr,   # *f32: Level-major lookup table (num_flood_levels, num_catchments)
    catchment_area_ptr,         # *f32: Catchment area
    river_width_ptr,             # *f32: River width
    river_length_ptr,            # *f32: River length
    # Constants
    num_catchments: tl.constexpr,
    num_flood_levels: tl.constexpr,
    ensemble_size: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    # Batch flags
    batched_runoff: tl.constexpr,
    batched_inflow: tl.constexpr,
    batched_river_height: tl.constexpr,
    batched_flood_depth_table_soa: tl.constexpr,
    batched_catchment_area: tl.constexpr,
    batched_river_width: tl.constexpr,
    batched_river_length: tl.constexpr,
    HAS_BIFURCATION: tl.constexpr = True,   # whether bifurcation module is active
    HAS_INFLOW: tl.constexpr = False,
    HAS_LEVEE: tl.constexpr = False,
    HAS_TOTAL_STORAGE_OUTPUT: tl.constexpr = False,
    num_inflow_gauges: tl.constexpr = 0,
):
    # --- Loop-based batched kernel ---
    # Grid = cdiv(num_catchments, BLOCK_SIZE), each block loops over members.
    # Shared (non-member) parameters are loaded once and reused across members,
    # reducing memory traffic and register pressure.
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < num_catchments
    time_step = tl.load(time_step_ptr)

    # ---- Load shared (non-member) parameters once ----
    if not batched_river_height:
        river_height_shared = tl.load(river_height_ptr + offs, mask=mask)
    if not batched_river_width:
        river_width_shared = tl.load(river_width_ptr + offs, mask=mask)
    if not batched_river_length:
        river_length_shared = tl.load(river_length_ptr + offs, mask=mask)
    if not batched_runoff:
        runoff_shared = tl.load(runoff_ptr + offs, mask=mask, other=0.0)
    # Pre-compute derived constants that don't change across members
    if not batched_river_height and not batched_river_width and not batched_river_length:
        river_max_storage_shared = river_length_shared * river_width_shared * river_height_shared

    # ---- Loop over members ----
    for t in tl.range(ensemble_size):
        member_offset = t * num_catchments
        idx = member_offset + offs

        # ---- 1. Storage update ----
        river_storage = tl.load(river_storage_ptr + idx, mask=mask, other=0.0)
        flood_storage = tl.load(flood_storage_ptr + idx, mask=mask, other=0.0)
        protected_storage = tl.zeros_like(flood_storage)
        if HAS_LEVEE:
            protected_storage = tl.load(
                protected_storage_ptr + idx, mask=mask, other=0.0,
            )
        river_inflow = tl.load(river_inflow_ptr + idx, mask=mask, other=0.0)
        flood_inflow = tl.load(flood_inflow_ptr + idx, mask=mask, other=0.0)
        river_outflow = tl.load(river_outflow_ptr + idx, mask=mask, other=0.0)
        flood_outflow = tl.load(flood_outflow_ptr + idx, mask=mask, other=0.0)
        if HAS_BIFURCATION:
            global_bifurcation_outflow = tl.load(global_bifurcation_outflow_ptr + idx, mask=mask, other=0.0)

        runoff = tl.load(runoff_ptr + idx, mask=mask, other=0.0) if batched_runoff else runoff_shared
        inflow = tl.zeros_like(river_outflow)
        if HAS_INFLOW:
            inflow_idx = tl.load(
                catchment_inflow_idx_ptr + offs, mask=mask, other=-1,
            )
            inflow_base = t * num_inflow_gauges if batched_inflow else 0
            inflow = tl.load(
                inflow_ptr + inflow_base + inflow_idx,
                mask=mask & (inflow_idx >= 0), other=0.0,
            )

        river_inflow = hm.to_compute(river_inflow, river_outflow)
        flood_inflow = hm.to_compute(flood_inflow, river_outflow)
        if HAS_BIFURCATION:
            global_bifurcation_outflow = hm.to_compute(global_bifurcation_outflow, river_outflow)

        total_storage_hp = update_storage_inline(
            river_storage, flood_storage, protected_storage,
            river_inflow, flood_inflow, river_outflow, flood_outflow,
            global_bifurcation_outflow if HAS_BIFURCATION else tl.zeros_like(river_outflow),
            runoff, inflow, tl.load(flood_fraction_ptr + idx, mask=mask, other=0.0),
            time_step, HAS_BIFURCATION, HAS_INFLOW, HAS_LEVEE,
        )
        total_storage = hm.to_compute(
            total_storage_hp, river_outflow,
        )
        stage_total = total_storage if HAS_LEVEE else total_storage_hp

        # ---- 2. Flood stage computation ----
        # Use pre-loaded shared values or load per-member batched values
        river_height = tl.load(river_height_ptr + idx, mask=mask) if batched_river_height else river_height_shared
        river_width = tl.load(river_width_ptr + idx, mask=mask) if batched_river_width else river_width_shared
        river_length = tl.load(river_length_ptr + idx, mask=mask) if batched_river_length else river_length_shared

        # Use pre-computed derived constants when possible
        if batched_river_height or batched_river_width or batched_river_length:
            river_max_storage = river_length * river_width * river_height
        else:
            river_max_storage = river_max_storage_shared

        is_wet = total_storage > river_max_storage
        if not HAS_LEVEE and stage_total.dtype != total_storage.dtype:
            any_tie = mask & (total_storage == river_max_storage)
            any_work = mask & (is_wet | any_tie)
        else:
            any_work = mask & is_wet
        if num_catchments < 1024 or tl.sum(any_work.to(tl.int32), 0) > 0:
            catchment_area = tl.load(
                catchment_area_ptr + (idx if batched_catchment_area else offs),
                mask=any_work,
                other=1.0,
            )
            catchment_width = hm.divide(catchment_area, river_length)
            width_increment = hm.divide(catchment_width, num_flood_levels)
            level = tl.where(is_wet, 0, -1)

            S_accum = river_max_storage
            prev_H = 0.0
            prev_W = river_width

            prev_total_storage = river_max_storage
            prev_flood_depth = 0.0
            next_flood_depth = 0.0

            # Table offset: when not batched, table_base_offset is 0 and addresses
            # don't depend on member -> Triton compiler can hoist these loads.
            if batched_flood_depth_table_soa:
                table_base_offset = member_offset * num_flood_levels
            else:
                table_base_offset = 0

            for i in tl.static_range(num_flood_levels):
                H_curr = tl.load(flood_depth_table_soa_ptr + table_base_offset + i * num_catchments + offs, mask=any_work, other=0.0)
                W_curr = river_width + (i + 1) * width_increment
                dS = river_length * 0.5 * (prev_W + W_curr) * (H_curr - prev_H)
                S_curr = S_accum + dS

                next_flood_depth = tl.where(level == i, H_curr, next_flood_depth)

                is_above = total_storage > S_curr
                if not HAS_LEVEE and stage_total.dtype != total_storage.dtype:
                    any_tie = any_tie | (any_work & (total_storage == S_curr))
                level += tl.where(is_above, 1, 0)
                prev_total_storage = tl.where(is_above, S_curr, prev_total_storage)
                prev_flood_depth = tl.where(is_above, H_curr, prev_flood_depth)

                S_accum = S_curr
                prev_H = H_curr
                prev_W = W_curr

            if not HAS_LEVEE and stage_total.dtype != total_storage.dtype:
                if tl.sum(any_tie.to(tl.int32), 0) > 0:
                    level = tl.where(stage_total > river_max_storage, 0, -1)
                    S_accum = river_max_storage
                    prev_H = 0.0
                    prev_W = river_width
                    prev_total_storage = river_max_storage
                    prev_flood_depth = 0.0
                    next_flood_depth = 0.0
                    for i in tl.static_range(num_flood_levels):
                        H_curr = tl.load(flood_depth_table_soa_ptr + table_base_offset + i * num_catchments + offs, mask=any_work, other=0.0)
                        W_curr = river_width + (i + 1) * width_increment
                        dS = river_length * 0.5 * (prev_W + W_curr) * (H_curr - prev_H)
                        S_curr = S_accum + dS
                        next_flood_depth = tl.where(level == i, H_curr, next_flood_depth)
                        is_above = stage_total > S_curr
                        level += tl.where(is_above, 1, 0)
                        prev_total_storage = tl.where(is_above, S_curr, prev_total_storage)
                        prev_flood_depth = tl.where(is_above, H_curr, prev_flood_depth)
                        S_accum = S_curr
                        prev_H = H_curr
                        prev_W = W_curr

            no_flood_cond = level < 0
            level = tl.maximum(level, 0)

            prev_total_width = river_width + level * width_increment

            flood_grad = tl.where(
                level == num_flood_levels,
                0.0,
                hm.divide(next_flood_depth - prev_flood_depth, width_increment)
            )

            diff_width = hm.sqrt(
                prev_total_width * prev_total_width +
                hm.divide(2.0 * (total_storage - prev_total_storage), flood_grad * river_length)
            ) - prev_total_width
            flood_depth_if_mid = prev_flood_depth + diff_width * flood_grad
            flood_depth_if_top = prev_flood_depth + hm.divide(total_storage - prev_total_storage, prev_total_width * river_length)

            flood_depth = tl.where(
                no_flood_cond, 0.0,
                tl.where(level == num_flood_levels, flood_depth_if_top, flood_depth_if_mid)
            )

            river_capacity = (
                river_max_storage + river_length * river_width * flood_depth
            )
            river_capacity_hp = river_capacity.to(total_storage_hp.dtype)
            if not HAS_LEVEE:
                river_capacity_hp = tl.minimum(river_capacity_hp, total_storage_hp)
            river_storage_final_hp = tl.where(
                no_flood_cond, total_storage_hp, river_capacity_hp,
            )
            river_storage_final = hm.to_compute(
                river_storage_final_hp, river_outflow,
            )
            river_depth = tl.maximum(hm.divide(hm.divide(river_storage_final, river_length), river_width), 0.0)

            flood_fraction_mid = tl.clamp(hm.divide((prev_total_width + diff_width - river_width) * river_length, catchment_area), 0.0, 1.0)
            flood_fraction = tl.where(
                no_flood_cond, 0.0,
                tl.where(level == num_flood_levels, 1.0, flood_fraction_mid)
            )

        else:
            river_storage_final_hp = total_storage_hp
            river_storage_final = total_storage
            river_depth = tl.maximum(hm.divide(hm.divide(river_storage_final, river_length), river_width), 0.0)
            flood_depth = tl.zeros_like(river_width)
            flood_fraction = tl.zeros_like(river_width)

        flood_storage_final_hp = tl.maximum(
            total_storage_hp - river_storage_final_hp, 0.0,
        )

        # Return to zero
        tl.store(outgoing_storage_ptr + idx, 0.0, mask=mask)

        # Store outputs
        tl.store(river_storage_ptr + idx, river_storage_final_hp, mask=mask)
        tl.store(flood_storage_ptr + idx, flood_storage_final_hp, mask=mask)
        if HAS_TOTAL_STORAGE_OUTPUT:
            tl.store(total_storage_ptr + idx, total_storage_hp, mask=mask)
        if HAS_LEVEE:
            tl.store(protected_storage_ptr + idx, 0.0, mask=mask)
        tl.store(river_depth_ptr      + idx, river_depth, mask=mask)
        tl.store(flood_depth_ptr      + idx, flood_depth, mask=mask)
        if HAS_LEVEE:
            tl.store(protected_depth_ptr + idx, tl.zeros_like(flood_depth), mask=mask)
        tl.store(flood_fraction_ptr   + idx, flood_fraction, mask=mask)


# -----------------------------------------------------------------------------
# Kernel: flood stage of the current storage (no storage update)
# -----------------------------------------------------------------------------
@triton.jit
def flood_stage_inline(
    total_storage_hp, river_height, catchment_area, river_width, river_length,
    table_col_ptr, table_stride, mask,
    num_flood_levels: tl.constexpr,
    HAS_LEVEE: tl.constexpr,
):
    """Split ``total_storage_hp`` between river and floodplain, as the stage of
    ``compute_flood_stage``; returns the river and flood storages and the
    river depth, flood depth and flooded fraction."""
    total_storage = hm.to_compute(total_storage_hp, river_length)
    stage_total = total_storage if HAS_LEVEE else total_storage_hp
    river_max_storage = river_length * river_width * river_height
    width_increment = hm.divide(hm.divide(catchment_area, river_length), num_flood_levels)

    level = tl.where(stage_total > river_max_storage, 0, -1)
    S_accum = river_max_storage
    prev_H = tl.zeros_like(river_max_storage)
    prev_W = river_width
    prev_total_storage = river_max_storage
    prev_flood_depth = tl.zeros_like(river_max_storage)
    next_flood_depth = tl.zeros_like(river_max_storage)
    for i in tl.static_range(num_flood_levels):
        H_curr = tl.load(table_col_ptr + i * table_stride, mask=mask, other=0.0)
        W_curr = river_width + (i + 1) * width_increment
        dS = river_length * 0.5 * (prev_W + W_curr) * (H_curr - prev_H)
        S_curr = S_accum + dS
        next_flood_depth = tl.where(level == i, H_curr, next_flood_depth)
        is_above = stage_total > S_curr
        level += tl.where(is_above, 1, 0)
        prev_total_storage = tl.where(is_above, S_curr, prev_total_storage)
        prev_flood_depth = tl.where(is_above, H_curr, prev_flood_depth)
        S_accum = S_curr
        prev_H = H_curr
        prev_W = W_curr

    no_flood_cond = level < 0
    level = tl.maximum(level, 0)
    prev_total_width = river_width + level * width_increment
    flood_grad = tl.where(
        level == num_flood_levels,
        0.0,
        hm.divide(next_flood_depth - prev_flood_depth, width_increment),
    )
    diff_width = hm.sqrt(
        prev_total_width * prev_total_width
        + hm.divide(2.0 * (total_storage - prev_total_storage), flood_grad * river_length)
    ) - prev_total_width
    flood_depth_if_mid = prev_flood_depth + diff_width * flood_grad
    flood_depth_if_top = prev_flood_depth + hm.divide(
        total_storage - prev_total_storage, prev_total_width * river_length
    )
    flood_depth = tl.where(
        no_flood_cond, 0.0,
        tl.where(level == num_flood_levels, flood_depth_if_top, flood_depth_if_mid),
    )

    river_capacity_hp = tl.zeros_like(total_storage_hp) + (
        river_max_storage + river_length * river_width * flood_depth
    )
    if not HAS_LEVEE:
        river_capacity_hp = tl.minimum(river_capacity_hp, total_storage_hp)
    river_storage_hp = tl.where(no_flood_cond, total_storage_hp, river_capacity_hp)
    river_storage = hm.to_compute(river_storage_hp, river_length)
    river_depth = tl.maximum(
        hm.divide(hm.divide(river_storage, river_length), river_width), 0.0
    )
    flood_fraction_mid = tl.clamp(
        hm.divide((prev_total_width + diff_width - river_width) * river_length, catchment_area),
        0.0, 1.0,
    )
    flood_fraction = tl.where(
        no_flood_cond, 0.0,
        tl.where(level == num_flood_levels, 1.0, flood_fraction_mid),
    )
    flood_storage_hp = tl.maximum(total_storage_hp - river_storage_hp, 0.0)
    return river_storage_hp, flood_storage_hp, river_depth, flood_depth, flood_fraction


@triton.jit
def initial_flood_stage_cells_inline(
    cell, catchment, mask,
    river_storage_ptr, flood_storage_ptr, protected_storage_ptr,
    river_depth_ptr, flood_depth_ptr, protected_depth_ptr, flood_fraction_ptr,
    river_height_ptr, flood_depth_table_soa_ptr, catchment_area_ptr,
    river_width_ptr, river_length_ptr,
    num_catchments: tl.constexpr,
    num_flood_levels: tl.constexpr,
    HAS_LEVEE: tl.constexpr,
    batched_river_height: tl.constexpr,
    batched_flood_depth_table_soa: tl.constexpr,
    batched_catchment_area: tl.constexpr,
    batched_river_width: tl.constexpr,
    batched_river_length: tl.constexpr,
):
    """Stage ``cell``, a member's slice of ``catchment``, in place."""
    total_storage_hp = (
        tl.load(river_storage_ptr + cell, mask=mask, other=0.0)
        + tl.load(flood_storage_ptr + cell, mask=mask, other=0.0)
    )
    if HAS_LEVEE:
        total_storage_hp += tl.load(protected_storage_ptr + cell, mask=mask, other=0.0)
    river_height = tl.load(
        river_height_ptr + (cell if batched_river_height else catchment), mask=mask, other=0.0
    )
    catchment_area = tl.load(
        catchment_area_ptr + (cell if batched_catchment_area else catchment), mask=mask, other=1.0
    )
    river_width = tl.load(
        river_width_ptr + (cell if batched_river_width else catchment), mask=mask, other=1.0
    )
    river_length = tl.load(
        river_length_ptr + (cell if batched_river_length else catchment), mask=mask, other=1.0
    )
    table_member_offset = (
        (cell // num_catchments) * (num_flood_levels * num_catchments)
        if batched_flood_depth_table_soa
        else 0
    )
    river_storage_hp, flood_storage_hp, river_depth, flood_depth, flood_fraction = (
        flood_stage_inline(
            total_storage_hp, river_height, catchment_area, river_width, river_length,
            flood_depth_table_soa_ptr + table_member_offset + catchment,
            num_catchments, mask, num_flood_levels, HAS_LEVEE,
        )
    )
    tl.store(river_storage_ptr + cell, river_storage_hp, mask=mask)
    tl.store(flood_storage_ptr + cell, flood_storage_hp, mask=mask)
    tl.store(river_depth_ptr + cell, river_depth, mask=mask)
    tl.store(flood_depth_ptr + cell, flood_depth, mask=mask)
    tl.store(flood_fraction_ptr + cell, flood_fraction, mask=mask)
    if HAS_LEVEE:
        tl.store(protected_storage_ptr + cell, tl.zeros_like(total_storage_hp), mask=mask)
        tl.store(protected_depth_ptr + cell, tl.zeros_like(flood_depth), mask=mask)


@triton.jit
def compute_initial_flood_stage_kernel(
    river_storage_ptr, flood_storage_ptr, protected_storage_ptr,
    river_depth_ptr, flood_depth_ptr, protected_depth_ptr, flood_fraction_ptr,
    river_height_ptr, flood_depth_table_soa_ptr, catchment_area_ptr,
    river_width_ptr, river_length_ptr,
    num_catchments: tl.constexpr,
    num_flood_levels: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    HAS_LEVEE: tl.constexpr = False,
):
    offs = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    initial_flood_stage_cells_inline(
        offs, offs, offs < num_catchments,
        river_storage_ptr, flood_storage_ptr, protected_storage_ptr,
        river_depth_ptr, flood_depth_ptr, protected_depth_ptr, flood_fraction_ptr,
        river_height_ptr, flood_depth_table_soa_ptr, catchment_area_ptr,
        river_width_ptr, river_length_ptr,
        num_catchments, num_flood_levels, HAS_LEVEE,
        False, False, False, False, False,
    )


@triton.jit
def compute_initial_flood_stage_batched_kernel(
    river_storage_ptr, flood_storage_ptr, protected_storage_ptr,
    river_depth_ptr, flood_depth_ptr, protected_depth_ptr, flood_fraction_ptr,
    river_height_ptr, flood_depth_table_soa_ptr, catchment_area_ptr,
    river_width_ptr, river_length_ptr,
    num_catchments: tl.constexpr,
    num_flood_levels: tl.constexpr,
    ensemble_size: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    batched_river_height: tl.constexpr,
    batched_flood_depth_table_soa: tl.constexpr,
    batched_catchment_area: tl.constexpr,
    batched_river_width: tl.constexpr,
    batched_river_length: tl.constexpr,
    HAS_LEVEE: tl.constexpr = False,
):
    # One lane per cell and member.
    cell = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    initial_flood_stage_cells_inline(
        cell, cell % num_catchments,
        cell < num_catchments * ensemble_size,
        river_storage_ptr, flood_storage_ptr, protected_storage_ptr,
        river_depth_ptr, flood_depth_ptr, protected_depth_ptr, flood_fraction_ptr,
        river_height_ptr, flood_depth_table_soa_ptr, catchment_area_ptr,
        river_width_ptr, river_length_ptr,
        num_catchments, num_flood_levels, HAS_LEVEE,
        batched_river_height, batched_flood_depth_table_soa, batched_catchment_area,
        batched_river_width, batched_river_length,
    )
