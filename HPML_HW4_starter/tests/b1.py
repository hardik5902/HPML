OK_FORMAT = True

test = {   'name': 'b1',
    'points': 7,
    'suites': [   {   'cases': [   {   'code': '>>> _m = prune_mask(torch.randn(6, 16, generator=torch.Generator().manual_seed(4)), 0.5)\n'
                                               '>>> (_m.dtype == torch.bool, tuple(_m.shape) == (6, 16), _m.sum(1).tolist() == [8] * 6)\n'
                                               '(True, True, True)',
                                       'failure_message': 'prune_mask returns the wrong dtype, shape or number of kept weights.',
                                       'hidden': False,
                                       'locked': False,
                                       'points': 2},
                                   {   'code': '>>> _w = torch.randn(6, 16, generator=torch.Generator().manual_seed(4))\n'
                                               '>>> (prune_mask(torch.tensor([[1.0, 1.0, 1.0, 1.0]]), 0.5, torch.tensor([1.0, 9.0, 9.0, 1.0])).tolist() == [[False, True, True, False]], '
                                               'torch.equal(prune_mask(_w, 0.5, torch.ones(16)), prune_mask(_w, 0.5)))\n'
                                               '(True, True)',
                                       'failure_message': 'prune_mask is wrong on the example or with equal input norms.',
                                       'hidden': False,
                                       'locked': False,
                                       'points': 3}],
                      'scored': True,
                      'setup': '',
                      'teardown': '',
                      'type': 'doctest'}]}
