using DelimitedFiles, Statistics
for f in ("on","off")
  A, h = readdlm("experiments/forecast_calibration/results/phase0_ext_$f.tsv", '\t'; header=true)
  col(n) = A[:, findfirst(==(n), vec(h))]
  d=col("d"); s=col("season"); H=col("h"); e=Float64.(col("logerr")); w=Float64.(col("wlog80"))
  println("ext=$f")
  for dd in (2,4,6,12), hh in (1,4)
    m = (d.==dd) .& (H.==hh)
    ss = unique(s[m])
    smeans = [mean(e[m .& (s.==q)]) for q in ss]
    within = sqrt(mean([var(e[m .& (s.==q)]) for q in ss]))
    fsd = sqrt(mean((w[m]./2.563).^2))
    ratio_season = [std(e[m .& (s.==q)]; corrected=false)/mean(w[m .& (s.==q)]./2.563) for q in ss]
    # season-bootstrap CI of overall ratio
    rs = Float64[]
    for b in 1:2000
      pick = rand(ss, length(ss)); idx = reduce(vcat, [findall(m .& (s.==q)) for q in pick])
      push!(rs, std(e[idx])/mean(w[idx]./2.563))
    end
    println(" d=$dd h=$hh bias=$(round(mean(e[m]);digits=3)) totsd=$(round(std(e[m]);digits=3)) between-season sd=$(round(std(smeans);digits=3)) within=$(round(within;digits=3)) fsd=$(round(fsd;digits=3)) ratio=$(round(std(e[m])/mean(w[m]./2.563);digits=2)) CI90=$(round.(quantile(rs,(0.05,0.95));digits=2)) per-season=$(round.(ratio_season;digits=1))")
  end
end
