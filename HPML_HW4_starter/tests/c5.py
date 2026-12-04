OK_FORMAT = True

test = {   'name': 'c5',
    'points': 10,
    'suites': [   {   'cases': [   {   'code': '>>> class _Pool:\n'
                                               '...     def __init__(self, n):\n'
                                               '...         self.num_blocks, self.free_blocks, self.ref_counts = (n, list(range(n)), [0] * n)\n'
                                               '...     def allocate(self):\n'
                                               '...         return self.free_blocks.pop()\n'
                                               '...     def release(self, b):\n'
                                               '...         self.free_blocks.append(b)\n'
                                               '>>> _g = torch.Generator().manual_seed(20)\n'
                                               '>>> _pool = _Pool(16)\n'
                                               '>>> _c = PagedKVCache(_pool, n_layers=1, n_kv_heads=2, head_dim=3, block_size=4)\n'
                                               '>>> _ref = {}\n'
                                               ">>> for _s in ['a', 'b']:\n"
                                               '...     _ = _c.add_sequence(_s)\n'
                                               '...     _ref[_s] = torch.empty(2, 0, 3)\n'
                                               ">>> for _s, _n in [('a', 3), ('b', 5), ('a', 2), ('b', 1), ('a', 4)]:\n"
                                               '...     _k = torch.randn(2, _n, 3, generator=_g)\n'
                                               '...     _ = _c.write(_s, 0, _c.reserve(_s, _n), _k, -_k)\n'
                                               '...     _ref[_s] = torch.cat([_ref[_s], _k], 1)\n'
                                               '>>> _ok = all((torch.equal(_c.gather(_s, 0)[0], _ref[_s]) and torch.equal(_c.gather(_s, 0)[1], -_ref[_s]) and (len(_c.block_tables[_s]) == '
                                               "math.ceil(_ref[_s].shape[1] / 4)) for _s in ['a', 'b']))\n"
                                               ">>> _ = _c.free_sequence('a')\n"
                                               ">>> _ = _c.free_sequence('b')\n"
                                               '>>> (_ok, len(_pool.free_blocks) == 16)\n'
                                               '(True, True)',
                                       'failure_message': 'Two interleaved sequences do not gather back their own tokens, hold too many blocks, or leak blocks when freed.',
                                       'hidden': False,
                                       'locked': False,
                                       'points': 2}],
                      'scored': True,
                      'setup': '',
                      'teardown': '',
                      'type': 'doctest'}]}
