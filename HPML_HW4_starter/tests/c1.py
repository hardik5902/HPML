OK_FORMAT = True

test = {   'name': 'c1',
    'points': 7,
    'suites': [   {   'cases': [   {   'code': '>>> _c = ContiguousKVCache()\n'
                                               '>>> _k1, _v1 = (torch.randn(2, 3, 4, 5), torch.randn(2, 3, 4, 5))\n'
                                               '>>> _k2, _v2 = (torch.randn(2, 3, 1, 5), torch.randn(2, 3, 1, 5))\n'
                                               '>>> _a = _c.update(0, _k1, _v1)\n'
                                               '>>> _b = _c.update(0, _k2, _v2)\n'
                                               '>>> (torch.equal(_a[0], _k1), torch.equal(_b[0], torch.cat([_k1, _k2], 2)), torch.equal(_b[1], torch.cat([_v1, _v2], 2)))\n'
                                               '(True, True, True)',
                                       'failure_message': 'ContiguousKVCache.update is wrong for one layer.',
                                       'hidden': False,
                                       'locked': False,
                                       'points': 2},
                                   {   'code': '>>> _c = ContiguousKVCache()\n'
                                               '>>> _k0, _k1 = (torch.randn(1, 2, 3, 4), torch.randn(1, 2, 2, 4))\n'
                                               '>>> _ = _c.update(0, _k0, -_k0)\n'
                                               '>>> _r = _c.update(1, _k1, -_k1)\n'
                                               '>>> (torch.equal(_r[0], _k1), torch.equal(_c.update(0, _k1, -_k1)[0], torch.cat([_k0, _k1], 2)))\n'
                                               '(True, True)',
                                       'failure_message': 'ContiguousKVCache.update mixes up layers.',
                                       'hidden': False,
                                       'locked': False,
                                       'points': 1},
                                   {   'code': '>>> _gc = generate_cached(model, prompt, 30, ContiguousKVCache())\n'
                                               '>>> (tuple(_gc.shape) == (3, 38), torch.equal(_gc, generate_uncached(model, prompt, 30)))\n'
                                               '(True, True)',
                                       'failure_message': 'generate_cached must return exactly the tokens of generate_uncached.',
                                       'hidden': False,
                                       'locked': False,
                                       'points': 1}],
                      'scored': True,
                      'setup': '',
                      'teardown': '',
                      'type': 'doctest'}]}
