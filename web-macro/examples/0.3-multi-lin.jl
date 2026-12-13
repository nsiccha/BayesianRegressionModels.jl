# label: multi-lin
# tier: 0
# status: open

loc ~ 1 + a + b + c + d
log(err) ~ 1
y1 .~ Normal.(loc, err)
