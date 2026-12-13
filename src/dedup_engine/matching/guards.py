"""Original baseline value compatibility guard with explicit dependencies."""

def baseline_safe_value_pair(f, a, b, value_type, dynamic_signature, identifier_key, value_stores, value_presence):
    if a == b:
        return True
    type_a = value_type(a)
    type_b = value_type(b)
    if type_a != type_b:
        return False
    sig_a = dynamic_signature(a)
    sig_b = dynamic_signature(b)
    if sig_a != sig_b:
        return False
    if sig_a or sig_b:
        return identifier_key(a) == identifier_key(b)
    sa = value_stores[f, a]
    sb = value_stores[f, b]
    same_store_contrast = any((sa[store] >= 2 and sb[store] >= 2 for store in sa.keys() & sb.keys()))
    if same_store_contrast and (not value_presence[f, a] & value_presence[f, b]):
        return False
    return True

