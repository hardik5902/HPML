OK_FORMAT = True

test = {   'name': 'c6',
    'points': 9,
    'suites': [   {   'cases': [   {   'code': '>>> _al = BlockAllocator(8)\n'
                                               '>>> _c = SharedPagedKVCache(_al, n_layers=1, n_kv_heads=2, head_dim=3, block_size=4)\n'
                                               ">>> _ = _c.add_sequence('parent')\n"
                                               '>>> _k0 = torch.randn(2, 6, 3, generator=torch.Generator().manual_seed(50))\n'
                                               ">>> _ = _c.write('parent', 0, _c.reserve('parent', 6), _k0, _k0)\n"
                                               '>>> _free = _al.num_free()\n'
                                               ">>> _ = _c.fork('parent', 'child')\n"
                                               '>>> _fork_free = _al.num_free() == _free\n'
                                               '>>> _ref = {}\n'
                                               ">>> for _sid, _seed in [('parent', 51), ('child', 52)]:\n"
                                               '...     _k1 = torch.randn(2, 1, 3, generator=torch.Generator().manual_seed(_seed))\n'
                                               '...     _ = _c.write(_sid, 0, _c.reserve(_sid, 1), _k1, _k1)\n'
                                               '...     _ref[_sid] = torch.cat([_k0, _k1], dim=1)\n'
                                               ">>> _tp, _tc = (_c.block_tables['parent'], _c.block_tables['child'])\n"
                                               '>>> (_fork_free, all((torch.equal(_c.gather(_sid, 0)[0], _ref[_sid]) for _sid in _ref)), _tp[0] == _tc[0], _al.ref_counts[_tp[0]] == 2, _tp[1] != '
                                               '_tc[1])\n'
                                               '(True, True, True, True, True)',
                                       'failure_message': 'The scenario of the diagram fails: forking allocated blocks, a sequence does not see its own last token, or blocks are not shared or copied '
                                                          'as described.',
                                       'hidden': False,
                                       'locked': False,
                                       'points': 2}],
                      'scored': True,
                      'setup': '',
                      'teardown': '',
                      'type': 'doctest'}]}
