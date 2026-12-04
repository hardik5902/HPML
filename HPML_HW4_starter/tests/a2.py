OK_FORMAT = True

test = {   'name': 'a2',
    'points': 9,
    'suites': [   {   'cases': [   {   'code': '>>> _w = torch.randn(3, 8, generator=torch.Generator().manual_seed(0))\n'
                                               '>>> _q, _s = quantize_groupwise(_w, bits=4, group_size=4)\n'
                                               '>>> (_q.dtype == torch.int8, tuple(_q.shape) == (3, 8), _s.dtype == torch.float32, tuple(_s.shape) == (3, 2))\n'
                                               '(True, True, True, True)',
                                       'failure_message': 'quantize_groupwise returns the wrong dtypes or shapes.',
                                       'hidden': False,
                                       'locked': False,
                                       'points': 2},
                                   {   'code': '>>> _w = torch.tensor([[1.0, -2.0, 3.0, -4.0, 0.5, 0.5, -0.5, 1.0]])\n'
                                               '>>> _q, _s = quantize_groupwise(_w, bits=8, group_size=4)\n'
                                               '>>> (_q.tolist() == [[32, -64, 95, -127, 64, 64, -64, 127]], torch.allclose(_s, torch.tensor([[4 / 127, 1 / 127]])))\n'
                                               '(True, True)',
                                       'failure_message': 'quantize_groupwise is wrong on the worked example.',
                                       'hidden': False,
                                       'locked': False,
                                       'points': 2}],
                      'scored': True,
                      'setup': '',
                      'teardown': '',
                      'type': 'doctest'}]}
