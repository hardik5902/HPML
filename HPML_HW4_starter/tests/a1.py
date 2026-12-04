OK_FORMAT = True

test = {   'name': 'a1',
    'points': 7,
    'suites': [   {   'cases': [   {   'code': '>>> _S, _Z = affine_params(-1.8, 2.5, 8)\n>>> (math.isclose(_S, 4.3 / 255, rel_tol=1e-06), _Z == -21, isinstance(_Z, int))\n(True, True, True)',
                                       'failure_message': 'affine_params is wrong on the worked example.',
                                       'hidden': False,
                                       'locked': False,
                                       'points': 2},
                                   {   'code': '>>> _q = affine_quantize(torch.tensor([[0.41, 0.0], [0.8, -0.6]]), 1 / 15, 8, 4, signed=False)\n'
                                               '>>> (_q.dtype == torch.int32, _q.tolist() == [[14, 8], [15, 0]], torch.allclose(affine_dequantize(_q, 1 / 15, 8), torch.tensor([[6, 0], [7, -8]]) / '
                                               '15))\n'
                                               '(True, True, True)',
                                       'failure_message': 'affine_quantize or affine_dequantize is wrong on the worked example.',
                                       'hidden': False,
                                       'locked': False,
                                       'points': 1}],
                      'scored': True,
                      'setup': '',
                      'teardown': '',
                      'type': 'doctest'}]}
