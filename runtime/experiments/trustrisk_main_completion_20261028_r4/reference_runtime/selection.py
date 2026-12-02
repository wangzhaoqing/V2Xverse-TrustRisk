FAMILIES=['GHO','ULT','IVI','CUT','RTV']
def jobs(families,levels,methods,conditions):
    return [(f+'_'+l,m,c) for l in dict.fromkeys(levels) for f in dict.fromkeys(families) for m in dict.fromkeys(methods) for c in dict.fromkeys(conditions)]
