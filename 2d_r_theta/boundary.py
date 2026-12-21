from params import nx, x0


def ptcle_bc(x, vx):
    mask_in = x <= x0
    x[mask_in] = 2*x0 - x[mask_in]
    vx[mask_in] = -vx[mask_in]

    mask_out = x >= nx + x0
    x[mask_out] = 2*(nx + x0) - x[mask_out]
    vx[mask_out] = -vx[mask_out]

    return x, vx
