import torch


def create_competition_matrix(dim, n_blocks, alpha=1.0, beta=1.0):
    """
    Competition matrix initialization function, adapted from
    (Ororbia & Kifer 2022; Nature Communications).

    hier noch dat paper:
    https://arxiv.org/abs/2012.03405

    Inputs:
    dim -> number of neurons
    n_blocks -> split neurons into n_blocks (groups)
    alpha -> self-excitation factor
    beta -> 

    Returns a blockdiagonal matrix with n_blocks whereas each block is the unit (ones) matrix and has a width of dim/n_blocks.
    """
    if (dim % n_blocks) > 0:
        raise Exception("Warning, dim is not a multiple of n_blocks")
    C = dim // n_blocks
    block = torch.ones(n_blocks, C, C)
    diag = torch.eye(dim)
    mat = torch.block_diag(*block)
    # The multiplication between mat and (1.0 - diag) is element-wise (Hadamard product)
    mat = (mat * (1.0 - diag))*beta + diag * alpha
    return mat


if __name__ == '__main__':
    mat = create_competition_matrix(10, 5)
    print(mat)

# D'fuq is this?! :D see above for an efficient impl.
# def create_competiion_matrix(z_dim, n_group, beta_scale=1.0, alpha_scale=1.0):
#     """
#     Competition matrix initialization function, adapted from
#     (Ororbia & Kifer 2022; Nature Communications).

#     hier noch dat paper:
#     https://arxiv.org/abs/2012.03405
#     """
#     diakg = torch.eye(z_dim)
#     V_l = None
#     g_shift = 0
#     while (z_dim - (n_group + g_shift)) >= 0:
#         if g_shift > 0:
#             left = torch.zeros([1, g_shift])
#             middle = torch.ones([1, n_group])
#             right = torch.zeros([1, z_dim - (n_group + g_shift)])
#             slice = torch.concat([left, middle, right], axis=1)
#             for n in range(n_group):
#                 V_l = torch.concat([V_l, slice], axis=0)
#         else:
#             middle = torch.ones([1, n_group])
#             right = torch.zeros([1, z_dim - n_group])
#             slice = torch.concat([middle, right], axis=1)
#             for n in range(n_group):
#                 if V_l is not None:
#                     V_l = torch.concat([V_l, slice], axis=0)
#                 else:
#                     V_l = slice
#         g_shift += n_group
#     import ipdb
#     ipdb.set_trace()
#     V_l = V_l * (1.0 - diag) * beta_scale + diag * alpha_scale
#     return V_l
