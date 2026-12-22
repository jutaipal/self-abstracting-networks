"""The sole ranking statistic for checkpointed extension screens."""
from decimal import Decimal, localcontext

def excess_numerator(observed,null_sum,draws):
    """D * (observed - mean null), exact even for counts above 2**53."""
    if draws<=0:raise ValueError('positive draw count required')
    return int(draws)*int(observed)-int(null_sum)

def saved_score(row,draws):
    if draws<=0:raise ValueError('positive draw count required')
    if 'excess_numerator' in row:
        if int(row['draws'])!=draws:raise ValueError('incompatible draw count')
        return int(row['excess_numerator'])
    # Old scores.tsv stored only the rounded display value. Bound the
    # rounding error and reject values without a unique integer recovery.
    with localcontext() as ctx:
        ctx.prec=50
        z=Decimal(str(row['excess']))*draws
        if not z.is_finite() or abs(z)>=2**49:raise ArithmeticError('ambiguous legacy excess')
        nearest=z.to_integral_value()
        if abs(z-nearest)>Decimal('0.25'):raise ArithmeticError('inexact legacy excess')
        return int(nearest)
