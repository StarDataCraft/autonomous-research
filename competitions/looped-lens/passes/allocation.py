"""Reserve k original positions before adding distinct supervised candidates."""
def allocate(original,learned,table,k):
    if k not in (0,2,5,8,10):
        raise ValueError('Expected a supported prefix length')
    result=list(original[:k])
    used={table[t] for t in result}
    for t in learned:
        if len(result)==10:
            break
        if table[t] not in used:
            result.append(t)
            used.add(table[t])
    if len(used)!=10 or -1 in used:
        raise ValueError('Expected ten usable lexical classes')
    return result
