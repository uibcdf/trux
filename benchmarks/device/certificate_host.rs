// Included beside the instrumented methods in the disposable consumer copy.
// Method 0 is the original certificate. Method 1 adds only phase timers.
// Method 2 also uses the candidate face signs.
impl Chart {
    #[allow(clippy::type_complexity)]
    pub fn experiment(
        points: &[[f64; 3]],
        weights: &[f64],
        cells: &[Row],
        workers: usize,
        allow_ties: bool,
        method: usize,
        run: &mut dyn FnMut(&[Row], &[usize]) -> Vec<u8>,
        phases: &mut [u64; 6],
    ) -> Result<
        (
            Vec<Row>,
            Vec<Row>,
            Option<Vec<bool>>,
            face_incidence::Incidence,
        ),
        CertificateError,
    > {
        let start = std::time::Instant::now();
        let chart =
            Self::new_filtered(points, weights).map_err(|_| CertificateError::InvalidCells)?;
        phases[4] = start.elapsed().as_nanos() as u64;
        let rows = cells.iter().copied();
        if method >= 2 {
            assert!(
                points.len() <= 40000
                    && cells.len() <= 600000
                    && orientation_certified::gradual_underflow()
            );
            assert!(points
                .iter()
                .flatten()
                .chain(weights)
                .all(|x| *x == 0. || (2f64.powi(-100)..=2f64.powi(100)).contains(&x.abs())));
        }
        let (oriented, canonical, mut slots) = match method {
            0 => {
                let (out, canon, slots) = chart.certified_order(rows, workers, allow_ties)?;
                (out.collect::<Vec<Row>>(), canon, slots)
            }
            1 => {
                let (out, canon, slots) =
                    chart.timed_order::<false>(rows, workers, allow_ties, run, phases)?;
                (out.collect(), canon, slots)
            }
            2 => {
                let (out, canon, slots) =
                    chart.timed_order::<true>(rows, workers, allow_ties, run, phases)?;
                (out.collect(), canon, slots)
            }
            3 => {
                let filter = crate::trx_predicates::Filters::<true>::new(points, weights);
                let (out, canon, slots) = chart
                    .compact_order::<false>(rows, workers, allow_ties, &filter, run, phases)?;
                (out.collect(), canon, slots)
            }
            4 | 5 => {
                let filter = crate::trx_predicates::Filters::<true>::new(points, weights);
                let (out, canon, slots) =
                    chart.compact_order::<true>(rows, workers, allow_ties, &filter, run, phases)?;
                (out.collect(), canon, slots)
            }
            _ => unreachable!(),
        };
        let visible = slots.represented.take();
        let emission = std::time::Instant::now();
        let incidence = slots.into_incidence(&oriented);
        phases[5] = emission.elapsed().as_nanos() as u64;
        Ok((oriented, canonical, visible, incidence))
    }
}

// Only the certified orientation lives across the entire proof.
// Rebuild a plane on demand for ambiguous signs and hidden sites.
struct Direction {
    positive: bool,
}

impl Direction {
    fn new(
        row: Row,
        filter: &crate::trx_predicates::Filters<'_, true>,
    ) -> Result<Self, CertificateError> {
        match filter.orient(row.map(|i| i as u32)) {
            std::cmp::Ordering::Equal => Err(CertificateError::FlatCell),
            order => Ok(Self {
                positive: order.is_gt(),
            }),
        }
    }

    fn positive_side(&self, slot: usize) -> bool {
        self.positive ^ slot.is_multiple_of(2)
    }

    fn at(
        &self,
        chart: &Chart,
        bounded: Option<&BoundedChart>,
        row: &Row,
        position: usize,
    ) -> Result<(), CertificateError> {
        let full = Plane::new(chart, *row, bounded)?;
        assert_eq!(self.positive, full.positive);
        full.at(chart, bounded, row, position)
    }
}
