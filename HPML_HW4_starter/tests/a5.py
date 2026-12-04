OK_FORMAT = True

test = {   'name': 'a5',
    'points': 5,
    'suites': [   {   'cases': [   {   'code': '>>> _w = torch.randn(4, 8, generator=torch.Generator().manual_seed(30))\n'
                                               '>>> _y = fake_quant_ste(_w, 4, 4)\n'
                                               '>>> (_y.dtype == torch.float32, tuple(_y.shape) == (4, 8), torch.allclose(_y, dequantize_groupwise(*quantize_groupwise(_w, 4, 4), 4), atol=1e-06))\n'
                                               '(True, True, True)',
                                       'failure_message': 'fake_quant_ste returns the wrong value, dtype or shape.',
                                       'hidden': False,
                                       'locked': False,
                                       'points': 2},
                                   {   'code': '>>> _w = torch.randn(4, 8, generator=torch.Generator().manual_seed(31)).requires_grad_()\n'
                                               '>>> _g = torch.randn(4, 8, generator=torch.Generator().manual_seed(32))\n'
                                               '>>> (fake_quant_ste(_w, 4, 4) * _g).sum().backward()\n'
                                               '>>> _w.grad is not None and torch.allclose(_w.grad, _g)\n'
                                               'True',
                                       'failure_message': 'fake_quant_ste gives the wrong gradient.',
                                       'hidden': False,
                                       'locked': False,
                                       'points': 1}],
                      'scored': True,
                      'setup': '',
                      'teardown': '',
                      'type': 'doctest'}]}
