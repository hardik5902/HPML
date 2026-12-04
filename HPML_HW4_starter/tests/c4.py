OK_FORMAT = True

test = {   'name': 'c4',
    'points': 6,
    'suites': [   {   'cases': [   {   'code': '>>> _a = BlockAllocator(4)\n'
                                               '>>> _ids = [_a.allocate() for _ in range(4)]\n'
                                               '>>> try:\n'
                                               '...     _ = _a.allocate()\n'
                                               '...     _mem = False\n'
                                               '... except MemoryError:\n'
                                               '...     _mem = True\n'
                                               '>>> _a.share(_ids[0])\n'
                                               '>>> _a.release(_ids[0])\n'
                                               '>>> _still = (_a.num_free(), _a.ref_counts[_ids[0]])\n'
                                               '>>> _a.release(_ids[0])\n'
                                               '>>> (sorted(_ids) == [0, 1, 2, 3], _mem, _still == (0, 1), _a.num_free() == 1, _a.allocate() == _ids[0])\n'
                                               '(True, True, True, True, True)',
                                       'failure_message': 'allocate, share or release is wrong on a 4-block pool.',
                                       'hidden': False,
                                       'locked': False,
                                       'points': 3}],
                      'scored': True,
                      'setup': '',
                      'teardown': '',
                      'type': 'doctest'}]}
