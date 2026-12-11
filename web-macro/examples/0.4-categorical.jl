# label: categorical
# tier: 0
# status: open

loc ~ 1 + c1
log(err) ~ 1
y1 .~ Normal.(loc, err)
