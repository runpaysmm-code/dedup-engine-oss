"""Exact decimal display of rational measurements."""
from fractions import Fraction

def finite_decimal(value):
    """Format a rational exactly; never round a repeating decimal."""
    v=Fraction(value);d=v.denominator;a=b=0
    while d%2==0: d//=2;a+=1
    while d%5==0: d//=5;b+=1
    if d!=1:
        return None
    digits=max(a,b)
    n=abs(v.numerator)*2**(digits-a)*5**(digits-b)
    raw=str(n).zfill(digits+1)
    out=raw[:-digits]+"."+raw[-digits:] if digits else raw
    return ("-" if v<0 else "")+out

