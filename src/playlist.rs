//! Module containing various functions to build playlists, as well as various
//! distance metrics.
//!
//! All of the distance functions are intended to be used in isolation
//! or with e.g. [dedup_playlist_custom_distance].
//!
//! They will yield different styles of playlists, so don't hesitate to
//! experiment with them if the [default][BuiltinMetric::Tuned] does not suit you.
use crate::{Analysis, BlissError, BlissResult, FeaturesVersion, Song, NUMBER_FEATURES};
use extended_isolation_forest::{Forest, ForestOptions};
use ndarray::{Array, Array1, Array2, Axis};
use ndarray_stats::QuantileExt;
use noisy_float::prelude::*;
use std::{collections::HashMap, rc::Rc, sync::Arc};

#[derive(Clone)]
/// A structure holding a distance metric for a specific [FeaturesVersion],
/// already fitted with initial seeds.
pub struct FittedMetric {
    features_version: FeaturesVersion,
    /// Internal distance function, computed against the initial pool
    distance: Arc<dyn Fn(&Analysis) -> f32 + Send + Sync>,
}

impl FittedMetric {
    /// Return the [FeaturesVersion] of the scorer.
    pub fn get_features_version(&self) -> FeaturesVersion {
        self.features_version
    }

    /// Create a [FittedMetric] from a specific [FeaturesVersion] and
    /// a distance metric.
    pub fn new(
        features_version: FeaturesVersion,
        distance: impl Fn(&Analysis) -> f32 + Send + Sync + 'static,
    ) -> Self {
        FittedMetric {
            features_version,
            distance: Arc::new(distance),
        }
    }

    /// Compute the distance between the fitted metric and another song.
    ///
    /// Panics if the underlying analysis is not compatible with the analysis
    /// the metric was fitted with.
    ///
    /// [FittedMetric::check_compatible] can beforehand be used to make sure the
    /// call won't fail.
    pub fn distance<T: Analyzed>(&self, other: T) -> f32 {
        (self.distance)(other.analysis())
    }

    /// Helper method returning the features_version of a list of [Analysis].
    ///
    /// Return an error if the seeds do not have the same [FeaturesVersion].
    fn features_version_of(seeds: &[&Analysis]) -> BlissResult<FeaturesVersion> {
        let features_version = seeds
            .first()
            .ok_or_else(|| BlissError::ProviderError(String::from("empty initial pool")))?
            .features_version;

        match seeds
            .iter()
            .find(|s| s.features_version != features_version)
        {
            Some(other) => Err(BlissError::ProviderError(format!(
                "cannot compare songs with different features version: {:?} and {:?}",
                other.features_version, features_version,
            ))),
            None => Ok(features_version),
        }
    }

    /// Given a set of [Analyzed] items, check if the underlying distance is compatible
    /// with the FittedMetric's [FeaturesVersion].
    pub fn check_compatible<T: Analyzed>(&self, seeds: &[T]) -> BlissResult<()> {
        let features_version = self.get_features_version();

        match seeds
            .iter()
            .find(|s| s.analysis().features_version != features_version)
        {
            Some(other) => Err(BlissError::ProviderError(format!(
                "cannot compare songs with different features version: {:?} and {:?}",
                other.analysis().features_version,
                self.features_version,
            ))),
            None => Ok(()),
        }
    }

    /// Given a set of initial seeds, and a distance function of the type
    /// d(x, y) -> f32, create a FittedMetric that stores those seeds.
    pub fn from_seeds_pairwise(
        seeds: &[&Analysis],
        distance: impl Fn(&Analysis, &Analysis) -> f32 + Send + Sync + 'static,
    ) -> BlissResult<Self> {
        let features_version = Self::features_version_of(seeds)?;

        let seeds: Vec<Analysis> = seeds
            .iter()
            .map(|s| (*s).to_owned())
            .collect::<Vec<Analysis>>();
        let distance = Arc::new(move |a: &Analysis| seeds.iter().map(|s| distance(s, a)).sum());

        Ok(FittedMetric {
            features_version,
            distance,
        })
    }
}

/// A metric, holding the logic to both process seeds and computing
/// the distance between seeds.
pub trait Metric {
    /// Return a [FittedMetric] using a provided set of initial seeds.
    ///
    /// Can be used to store the seeds, as well as handling a training step.
    fn get_fitted_metric(&self, seeds: &[&Analysis]) -> BlissResult<FittedMetric>;
}

#[derive(Clone, Default)]
/// Pre-implemented distance metrics.
pub enum BuiltinMetric {
    /// The default distance metric, that should give the best results on most libraries.
    /// Use if in doubt.
    #[default]
    Tuned,
    /// A simple Euclidean distance metric.
    Euclidean,
    /// A simple cosine distance metric.
    Cosine,
    /// A custom, weighted distance metric. Use if you want to customize
    /// the impact each song's component (timbre, rhythm, etc) has.
    Weighted(Array2<f32>),
    /// An extended isolation Forest algorithm, trained on seeds. Works only
    /// for multiple initial songs.
    Forest(ForestOptions),
}

impl Metric for BuiltinMetric {
    fn get_fitted_metric(&self, seeds: &[&Analysis]) -> BlissResult<FittedMetric> {
        match self {
            BuiltinMetric::Euclidean => FittedMetric::from_seeds_pairwise(seeds, |a, b| {
                euclidean_distance(&a.as_arr1(), &b.as_arr1())
            }),
            BuiltinMetric::Cosine => FittedMetric::from_seeds_pairwise(seeds, |a, b| {
                cosine_distance(&a.as_arr1(), &b.as_arr1())
            }),
            BuiltinMetric::Tuned => {
                let version = FittedMetric::features_version_of(seeds)?;
                let m = version.feature_weights();
                FittedMetric::from_seeds_pairwise(seeds, move |a, b| {
                    mahalanobis_distance(&a.as_arr1(), &b.as_arr1(), &m)
                })
            }
            BuiltinMetric::Weighted(m) => {
                let features_version_count =
                    FittedMetric::features_version_of(seeds)?.feature_count();

                let m_dimension = m.dim();

                if m_dimension != (features_version_count, features_version_count) {
                    return Err(BlissError::ProviderError(
                        format!("provided distance matrix size ({m_dimension:?}) is different from input seeds' feature number ({features_version_count:?})"))
                    );
                }

                let m = m.to_owned();

                FittedMetric::from_seeds_pairwise(seeds, move |a, b| {
                    mahalanobis_distance(&a.as_arr1(), &b.as_arr1(), &m)
                })
            }
            BuiltinMetric::Forest(options) => {
                let version = FittedMetric::features_version_of(seeds)?;

                if version != FeaturesVersion::LATEST {
                    return Err(BlissError::ProviderError(
                        format!("the isolation forest distance can only be used with the latest features version. Found version {version:?}"))
                    );
                }

                let training_data = &*seeds
                    .iter()
                    .map(|s| feature_array1_to_array(&s.as_arr1()))
                    .collect::<Vec<_>>();

                let mut opts = options.clone();
                if options.sample_size > seeds.len() {
                    opts.sample_size = options.sample_size.min(seeds.len());
                }
                let forest = Forest::from_slice(training_data, &opts).map_err(|e| {
                    BlissError::ProviderError(format!("could not train the forest: {:?}", e))
                })?;
                let distance =
                    move |a: &Analysis| forest.score(&feature_array1_to_array(&a.as_arr1())) as f32;
                Ok(FittedMetric::new(version, distance))
            }
        }
    }
}

/// A component that has an [Analysis] attached to it (usually a song).
pub trait Analyzed {
    /// Returns the item's analysis.
    fn analysis(&self) -> &Analysis;
}

impl Analyzed for Analysis {
    fn analysis(&self) -> &Analysis {
        self
    }
}

impl Analyzed for Song {
    fn analysis(&self) -> &Analysis {
        &self.analysis
    }
}

impl<T: Analyzed + ?Sized> Analyzed for &T {
    fn analysis(&self) -> &Analysis {
        (**self).analysis()
    }
}

impl<T: Analyzed + ?Sized> Analyzed for Box<T> {
    fn analysis(&self) -> &Analysis {
        (**self).analysis()
    }
}

impl<T: Analyzed + ?Sized> Analyzed for Arc<T> {
    fn analysis(&self) -> &Analysis {
        (**self).analysis()
    }
}

impl<T: Analyzed + ?Sized> Analyzed for Rc<T> {
    fn analysis(&self) -> &Analysis {
        (**self).analysis()
    }
}

impl<F> Metric for F
where
    F: Fn(&Array1<f32>, &Array1<f32>) -> f32 + Send + Sync + Clone + 'static,
{
    fn get_fitted_metric(&self, seeds: &[&Analysis]) -> BlissResult<FittedMetric> {
        let distance_function = self.clone();
        FittedMetric::from_seeds_pairwise(seeds, move |a, b| {
            distance_function(&a.as_arr1(), &b.as_arr1())
        })
    }
}

/// Return the [euclidean
/// distance](https://en.wikipedia.org/wiki/Euclidean_distance#Higher_dimensions)
/// between two vectors. Simple, but does not necessarily result in the best playlists.
/// See [BuiltinMetric::Tuned] for the recommended weighted alternative.
pub fn euclidean_distance(a: &Array1<f32>, b: &Array1<f32>) -> f32 {
    // Could be any square symmetric positive semi-definite matrix;
    // just no metric learning has been done yet.
    // See https://lelele.io/thesis.pdf chapter 4.
    let m = Array::eye(a.len());
    (a - b).dot(&m).dot(&(a - b)).sqrt()
}

/// Return the [cosine
/// distance](https://en.wikipedia.org/wiki/Cosine_similarity#Angular_distance_and_similarity)
/// between two vectors.
pub fn cosine_distance(a: &Array1<f32>, b: &Array1<f32>) -> f32 {
    let similarity = a.dot(b) / (a.dot(a).sqrt() * b.dot(b).sqrt());
    1. - similarity
}

/// Returns the Mahalanobis distance between two vectors, also the weighted
/// distance between those two vectors. The weight is made according to the
/// distance matrix m.
/// In most cases, building a Mahalanobis distance function using
/// [BuiltinMetric::Weighted] and using it makes more sense, since it
/// makes it usable with the other provided functions such as [closest_to_songs]
/// and [song_to_song].
pub fn mahalanobis_distance(a: &Array1<f32>, b: &Array1<f32>, m: &Array2<f32>) -> f32 {
    (a - b).dot(m).dot(&(a - b)).sqrt()
}

/// Given a set of seed feature vectors, compute a diagonal Mahalanobis weight
/// matrix where dimensions with low variance (seeds agree) get high weight,
/// and dimensions with high variance get low weight.
///
/// This is useful for dynamically adapting the distance metric to emphasize
/// the characteristics that a set of seed songs have in common.
///
/// Returns an error if:
/// - fewer than 2 seeds are provided (variance is undefined for a single point),
/// - the feature vectors are empty (zero-length), or
/// - any seed has a different length than the first seed.
///
/// # Arguments
///
/// * `seeds` - Feature vectors of the seed songs (each must have the same length).
///
/// # Example
///
/// ```
/// use ndarray::{arr1, Array2};
/// use bliss_audio::playlist::variance_based_weight_matrix;
///
/// let seed1 = arr1(&[0.3, 0.8, 0.5]);
/// let seed2 = arr1(&[0.3, 0.2, 0.5]);
/// // Dimension 0 and 2 are identical across seeds → high weight
/// // Dimension 1 varies → low weight
/// let m = variance_based_weight_matrix(&[seed1, seed2]).unwrap();
/// assert!(m[[0, 0]] > m[[1, 1]]); // stable dimension weighted higher
/// ```
pub fn variance_based_weight_matrix(seeds: &[Array1<f32>]) -> BlissResult<Array2<f32>> {
    if seeds.len() < 2 {
        return Err(BlissError::ProviderError(String::from(
            "seeds must contain more than one element",
        )));
    }
    let n = seeds[0].len();
    if n == 0 {
        return Err(BlissError::ProviderError(String::from(
            "seed feature vectors must not be empty",
        )));
    }
    if seeds.iter().any(|s| s.len() != n) {
        return Err(BlissError::ProviderError(String::from(
            "all seed feature vectors must have the same length",
        )));
    }
    let n_seeds = seeds.len() as f32;

    // Compute mean per dimension
    let mut mean = Array1::<f32>::zeros(n);
    for seed in seeds {
        mean += seed;
    }
    mean /= n_seeds;

    // Compute variance per dimension
    let mut variance = Array1::<f32>::zeros(n);
    for seed in seeds {
        let diff = seed - &mean;
        variance = variance + &diff * &diff;
    }
    variance /= n_seeds;

    // Inverse variance weighting (epsilon prevents division by zero)
    let epsilon = 1e-6;
    let mut weights = variance.mapv(|v| 1.0 / (v + epsilon));

    // Normalize so weights sum to n (preserve overall distance scale)
    let sum: f32 = weights.sum();
    weights *= n as f32 / sum;

    // Build diagonal matrix
    let mut m = Array2::<f32>::zeros((n, n));
    for i in 0..n {
        m[[i, i]] = weights[i];
    }
    Ok(m)
}

fn feature_array1_to_array(f: &Array1<f32>) -> [f32; NUMBER_FEATURES] {
    f.as_slice()
        .expect("Couldn't convert feature vector to slice")
        .try_into()
        .expect("Couldn't convert slice to array")
}

/// Return a playlist made of songs as close as possible to `initial_songs` from
/// the pool of songs in `candidate_songs`, using `metric` to quantify the distance
/// between songs.
pub fn closest_to_songs<T: Analyzed + Clone>(
    initial_songs: &[T],
    candidate_songs: &[T],
    metric: impl Metric,
) -> BlissResult<impl Iterator<Item = T>> {
    let initial_songs = initial_songs
        .iter()
        .map(|c| c.analysis())
        .collect::<Vec<_>>();
    let scorer = metric.get_fitted_metric(initial_songs.as_slice())?;
    scorer.check_compatible(candidate_songs)?;
    let mut candidate_songs = candidate_songs.to_vec();
    candidate_songs.sort_by_cached_key(|song| n32((scorer.distance)(song.analysis())));
    Ok(candidate_songs.into_iter())
}

struct SongToSongIterator<T: Analyzed + Clone, M: Metric> {
    pool: Vec<T>,
    metric: M,
    fitted_metric: FittedMetric,
}

impl<T: Analyzed + Clone, M: Metric> Iterator for SongToSongIterator<T, M> {
    type Item = T;

    // The first call to `next` will use the pre-fitted metric with the initial songs.
    //
    // Subsequent ones will just fit it against the next song in the pool.
    fn next(&mut self) -> Option<T> {
        if self.pool.is_empty() {
            return None;
        }
        let distances: Array1<f32> = Array::from_shape_fn(self.pool.len(), |j| {
            (self.fitted_metric.distance)(self.pool[j].analysis())
        });

        let idx = distances.argmin().unwrap();
        let song = self.pool.remove(idx);
        self.fitted_metric = self
            .metric
            .get_fitted_metric(&[song.analysis()])
            .expect("failed to fit the metric in the SongToSongIterator.");
        Some(song)
    }
}

/// Return an iterator of sorted songs from `candidate_songs` using
/// `metric` to build a metric to quantify the distance between songs,
/// ordering by the smallest distance between each song.
/// Does NOT work with [BuiltinMetric::Forest].
///
/// If the generated playlist is `[song1, song2, song3, song4]`, it means
/// song2 is closest to song1, song3 is closest to song2, and song4 is closest
/// to song3.
///
/// Note that this has a tendency to go from one style to the other very fast,
/// and it can be slow on big libraries.
///
/// # Panics
/// Panic if the metric is not compatible with a specific song's value.
/// Also panic if the distance metric needs more than one seed song at a time,
/// since it will try to build the following iterations from the last song.
pub fn song_to_song<T: Analyzed + Clone>(
    initial_songs: &[T],
    candidate_songs: &[T],
    metric: impl Metric,
) -> BlissResult<impl Iterator<Item = T>> {
    let vectors = initial_songs
        .iter()
        .map(|s| s.analysis())
        .collect::<Vec<_>>();

    let fitted_metric = metric.get_fitted_metric(&vectors)?;
    fitted_metric.check_compatible(candidate_songs)?;

    let iterator = SongToSongIterator {
        metric,
        pool: candidate_songs.to_vec(),
        fitted_metric,
    };
    Ok(iterator.into_iter())
}

/// Remove duplicate songs from a playlist.
///
/// Two songs are considered duplicates if they either have the same,
/// non-empty title and artist name, or if they are close enough in terms
/// of distance.
///
/// # Arguments
///
/// * `playlist`: The playlist to remove duplicates from.
/// * `distance_threshold`: The distance threshold under which two songs are
///   considered identical. If `None`, a default value of 0.05 will be used.
///
/// # Returns
///
/// An Iterator over the deduplicated songs.
pub fn dedup_playlist<T: AsRef<Song>>(
    playlist: impl Iterator<Item = T>,
    distance_threshold: Option<f32>,
) -> impl Iterator<Item = T> {
    dedup_playlist_custom_distance(playlist, distance_threshold, BuiltinMetric::Euclidean)
}

/// Remove duplicate songs from a playlist, using a custom distance
/// metric.
///
/// Two songs are considered duplicates if they either have the same,
/// non-empty title and artist name, or if they are close enough in terms
/// of distance.
///
/// # Arguments
///
/// * `playlist`: The playlist to remove duplicates from.
/// * `distance_threshold`: The distance threshold under which two songs are
///   considered identical. If `None`, a default value of 0.05 will be used.
/// * `metric`: A custom distance metric.
///
/// # Returns
///
/// An Iterator over the deduplicated songs.
///
/// # Panics
///
/// Panic if the playlist is made of songs with different [FeaturesVersion].
pub fn dedup_playlist_custom_distance<T: AsRef<Song>>(
    playlist: impl Iterator<Item = T>,
    distance_threshold: Option<f32>,
    metric: impl Metric,
) -> impl Iterator<Item = T> {
    let mut peekable = playlist.peekable();
    let final_iterator = std::iter::from_fn(move || {
        if let Some(s1) = peekable.next() {
            loop {
                if let Some(s2) = peekable.peek() {
                    let s1_ref = s1.as_ref();
                    let s2_ref = s2.as_ref();
                    let vector = [&s1_ref.analysis];
                    let scorer = metric
                        .get_fitted_metric(&vector)
                        .expect("tried to build a playlist from different analyses versions.");
                    let is_same = n32((scorer.distance)(&s2_ref.analysis))
                        < distance_threshold.unwrap_or(0.05)
                        || (s1_ref.title.is_some()
                            && s2_ref.title.is_some()
                            && s1_ref.artist.is_some()
                            && s2_ref.artist.is_some()
                            && s1_ref.title == s2_ref.title
                            && s1_ref.artist == s2_ref.artist);
                    if is_same {
                        peekable.next();
                        continue;
                    } else {
                        return Some(s1);
                    }
                }
                return Some(s1);
            }
        }
        None
    });
    final_iterator
}

/// Return a list of albums in a `pool` of songs that are similar to
/// songs in `group`, discarding songs that don't belong to an album.
/// It basically makes an "album" playlist from the `pool` of songs.
///
/// `group` should be ordered by track number.
///
/// Songs from `group` would usually just be songs from an album, but not
/// necessarily - they are discarded from `pool` no matter what.
///
/// # Arguments
///
/// * `group` - A small group of songs, e.g. an album.
/// * `pool` - A pool of songs to find similar songs in, e.g. a user's song
///   library.
///
/// # Returns
///
/// A vector of songs, including `group` at the beginning, that you
/// most likely want to plug in your audio player by using something like
/// `ret.map(|song| song.path.to_owned()).collect::<Vec<PathBuf>>()`.
pub fn closest_album_to_group<T: AsRef<Song> + Clone>(
    group: Vec<T>,
    pool: Vec<T>,
) -> BlissResult<Vec<T>> {
    let mut albums_analysis: HashMap<&str, Array2<f32>> = HashMap::new();
    let mut albums = Vec::new();

    // Remove songs from the group from the pool.
    let pool = pool
        .into_iter()
        .filter(|s| !group.iter().any(|gs| gs.as_ref() == s.as_ref()))
        .collect::<Vec<_>>();
    for song in &pool {
        if let Some(album) = &song.as_ref().album {
            if let Some(analysis) = albums_analysis.get_mut(album as &str) {
                analysis
                    .push_row(song.as_ref().analysis.as_arr1().view())
                    .map_err(|e| {
                        BlissError::ProviderError(format!("while computing distances: {e}"))
                    })?;
            } else {
                let mut array = Array::zeros((1, song.as_ref().analysis.as_arr1().len()));
                array.assign(&song.as_ref().analysis.as_arr1());
                albums_analysis.insert(album, array);
            }
        }
    }
    let number_features = group[0].as_ref().analysis.as_vec().len();
    let mut group_analysis = Array::zeros((group.len(), number_features));
    for (song, mut column) in group.iter().zip(group_analysis.axis_iter_mut(Axis(0))) {
        column.assign(&song.as_ref().analysis.as_arr1());
    }
    let first_analysis = group_analysis
        .mean_axis(Axis(0))
        .ok_or_else(|| BlissError::ProviderError(String::from("Mean of empty slice")))?;
    for (album, analysis) in albums_analysis.iter() {
        let mean_analysis = analysis
            .mean_axis(Axis(0))
            .ok_or_else(|| BlissError::ProviderError(String::from("Mean of empty slice")))?;
        let album = album.to_owned();
        albums.push((album, mean_analysis.to_owned()));
    }

    albums.sort_by_key(|(_, analysis)| n32(euclidean_distance(&first_analysis, analysis)));
    let mut playlist = group;
    for (album, _) in albums {
        let mut al = pool
            .iter()
            .filter(|s| s.as_ref().album.as_deref() == Some(album))
            .cloned()
            .collect::<Vec<T>>();
        al.sort_by(|s1, s2| {
            let track_number1 = s1.as_ref().track_number.to_owned();
            let track_number2 = s2.as_ref().track_number.to_owned();
            let disc_number1 = s1.as_ref().disc_number.to_owned();
            let disc_number2 = s2.as_ref().disc_number.to_owned();
            (disc_number1, track_number1).cmp(&(disc_number2, track_number2))
        });
        playlist.extend(al);
    }
    Ok(playlist)
}

#[cfg(test)]
mod test {
    use super::*;
    use crate::{Analysis, FeaturesVersion};
    use ndarray::arr1;
    use std::path::Path;

    #[derive(Debug, Clone, PartialEq)]
    struct CustomSong {
        something: bool,
        bliss_song: Song,
    }

    impl AsRef<Song> for CustomSong {
        fn as_ref(&self) -> &Song {
            &self.bliss_song
        }
    }

    impl Analyzed for CustomSong {
        fn analysis(&self) -> &Analysis {
            &self.bliss_song.analysis()
        }
    }

    #[test]
    fn test_dedup_playlist_custom_distance() {
        let first_song = Song {
            path: Path::new("path-to-first").to_path_buf(),
            analysis: Analysis::new(
                vec![
                    1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1.,
                    1., 1., 1.,
                ],
                FeaturesVersion::LATEST,
            )
            .unwrap(),
            ..Default::default()
        };
        let first_song_dupe = Song {
            path: Path::new("path-to-dupe").to_path_buf(),
            analysis: Analysis::new(
                vec![
                    1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1.,
                    1., 1., 1.,
                ],
                FeaturesVersion::LATEST,
            )
            .unwrap(),
            ..Default::default()
        };

        let second_song = Song {
            path: Path::new("path-to-second").to_path_buf(),
            analysis: Analysis::new(
                vec![
                    2., 2., 2., 2., 2., 2., 2., 2., 2., 2., 2., 2., 2., 2., 2., 2., 1.9, 1., 1.,
                    1., 1., 1., 1.,
                ],
                FeaturesVersion::LATEST,
            )
            .unwrap(),
            title: Some(String::from("dupe-title")),
            artist: Some(String::from("dupe-artist")),
            ..Default::default()
        };
        let third_song = Song {
            path: Path::new("path-to-third").to_path_buf(),
            title: Some(String::from("dupe-title")),
            artist: Some(String::from("dupe-artist")),
            analysis: Analysis::new(
                vec![
                    2., 2., 2., 2., 2., 2., 2., 2., 2., 2., 2., 2., 2., 2., 2., 2., 2.5, 1., 1.,
                    1., 1., 1., 1.,
                ],
                FeaturesVersion::LATEST,
            )
            .unwrap(),
            ..Default::default()
        };
        let fourth_song = Song {
            path: Path::new("path-to-fourth").to_path_buf(),
            artist: Some(String::from("no-dupe-artist")),
            title: Some(String::from("dupe-title")),
            analysis: Analysis::new(
                vec![
                    2., 2., 2., 2., 2., 2., 2., 2., 2., 2., 2., 2., 2., 2., 2., 2., 0., 1., 1., 1.,
                    1., 1., 1.,
                ],
                FeaturesVersion::LATEST,
            )
            .unwrap(),
            ..Default::default()
        };
        let fifth_song = Song {
            path: Path::new("path-to-fourth").to_path_buf(),
            analysis: Analysis::new(
                vec![
                    2., 2., 2., 2., 2., 2., 2., 2., 2., 2., 2., 2., 2., 2., 2., 2., 0.001, 1., 1.,
                    1., 1., 1., 1.,
                ],
                FeaturesVersion::LATEST,
            )
            .unwrap(),
            ..Default::default()
        };

        let playlist = vec![
            first_song.to_owned(),
            first_song_dupe.to_owned(),
            second_song.to_owned(),
            third_song.to_owned(),
            fourth_song.to_owned(),
            fifth_song.to_owned(),
        ];
        let playlist =
            dedup_playlist_custom_distance(playlist.into_iter(), None, BuiltinMetric::Euclidean)
                .collect::<Vec<_>>();
        assert_eq!(
            playlist,
            vec![
                first_song.to_owned(),
                second_song.to_owned(),
                fourth_song.to_owned(),
            ],
        );
        let playlist = vec![
            first_song.to_owned(),
            first_song_dupe.to_owned(),
            second_song.to_owned(),
            third_song.to_owned(),
            fourth_song.to_owned(),
            fifth_song.to_owned(),
        ];
        let playlist = dedup_playlist_custom_distance(
            playlist.into_iter(),
            Some(20.),
            BuiltinMetric::Euclidean,
        )
        .collect::<Vec<_>>();
        assert_eq!(playlist, vec![first_song.to_owned()]);
        let playlist = vec![
            first_song.to_owned(),
            first_song_dupe.to_owned(),
            second_song.to_owned(),
            third_song.to_owned(),
            fourth_song.to_owned(),
            fifth_song.to_owned(),
        ];
        let playlist = dedup_playlist(playlist.into_iter(), Some(20.)).collect::<Vec<_>>();
        assert_eq!(playlist, vec![first_song.to_owned()]);
        let playlist = vec![
            first_song.to_owned(),
            first_song_dupe.to_owned(),
            second_song.to_owned(),
            third_song.to_owned(),
            fourth_song.to_owned(),
            fifth_song.to_owned(),
        ];
        let playlist = dedup_playlist(playlist.into_iter(), None).collect::<Vec<_>>();
        assert_eq!(
            playlist,
            vec![
                first_song.to_owned(),
                second_song.to_owned(),
                fourth_song.to_owned(),
            ]
        );

        let first_song = CustomSong {
            bliss_song: first_song,
            something: true,
        };
        let second_song = CustomSong {
            bliss_song: second_song,
            something: true,
        };
        let first_song_dupe = CustomSong {
            bliss_song: first_song_dupe,
            something: true,
        };
        let third_song = CustomSong {
            bliss_song: third_song,
            something: true,
        };
        let fourth_song = CustomSong {
            bliss_song: fourth_song,
            something: true,
        };

        let fifth_song = CustomSong {
            bliss_song: fifth_song,
            something: true,
        };

        let playlist = vec![
            first_song.to_owned(),
            first_song_dupe.to_owned(),
            second_song.to_owned(),
            third_song.to_owned(),
            fourth_song.to_owned(),
            fifth_song.to_owned(),
        ];
        let playlist =
            dedup_playlist_custom_distance(playlist.into_iter(), None, BuiltinMetric::Euclidean)
                .collect::<Vec<_>>();
        assert_eq!(
            playlist,
            vec![
                first_song.to_owned(),
                second_song.to_owned(),
                fourth_song.to_owned(),
            ],
        );
        let playlist = vec![
            first_song.to_owned(),
            first_song_dupe.to_owned(),
            second_song.to_owned(),
            third_song.to_owned(),
            fourth_song.to_owned(),
            fifth_song.to_owned(),
        ];
        let playlist =
            dedup_playlist_custom_distance(playlist.into_iter(), Some(0.1), BuiltinMetric::Cosine)
                .collect::<Vec<_>>();
        assert_eq!(playlist, vec![first_song.to_owned()]);
        let playlist = vec![
            first_song.to_owned(),
            first_song_dupe.to_owned(),
            second_song.to_owned(),
            third_song.to_owned(),
            fourth_song.to_owned(),
            fifth_song.to_owned(),
        ];
        let playlist = dedup_playlist(playlist.into_iter(), Some(20.)).collect::<Vec<_>>();
        assert_eq!(playlist, vec![first_song.to_owned()]);
        let playlist = vec![
            first_song.to_owned(),
            first_song_dupe.to_owned(),
            second_song.to_owned(),
            third_song.to_owned(),
            fourth_song.to_owned(),
            fifth_song.to_owned(),
        ];
        let playlist = dedup_playlist(playlist.into_iter(), None).collect::<Vec<_>>();
        assert_eq!(
            playlist,
            vec![
                first_song.to_owned(),
                second_song.to_owned(),
                fourth_song.to_owned(),
            ]
        );
    }

    #[test]
    fn test_song_to_song() {
        let first_song = Song {
            path: Path::new("path-to-first").to_path_buf(),
            analysis: Analysis::new(
                vec![
                    1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1.,
                    1., 1., 1.,
                ],
                FeaturesVersion::LATEST,
            )
            .unwrap(),
            ..Default::default()
        };
        let first_song_dupe = Song {
            path: Path::new("path-to-dupe").to_path_buf(),
            analysis: Analysis::new(
                vec![
                    1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1.,
                    1., 1., 1.,
                ],
                FeaturesVersion::LATEST,
            )
            .unwrap(),
            ..Default::default()
        };

        let second_song = Song {
            path: Path::new("path-to-second").to_path_buf(),
            analysis: Analysis::new(
                vec![
                    2., 2., 2., 2., 2., 2., 2., 2., 2., 2., 2., 2., 2., 2., 2., 2., 1.9, 1., 1.,
                    1., 1., 1., 1.,
                ],
                FeaturesVersion::LATEST,
            )
            .unwrap(),
            ..Default::default()
        };
        let third_song = Song {
            path: Path::new("path-to-third").to_path_buf(),
            analysis: Analysis::new(
                vec![
                    2., 2., 2., 2., 2., 2., 2., 2., 2., 2., 2., 2., 2., 2., 2., 2., 2.5, 1., 1.,
                    1., 1., 1., 1.,
                ],
                FeaturesVersion::LATEST,
            )
            .unwrap(),
            ..Default::default()
        };
        let fourth_song = Song {
            path: Path::new("path-to-fourth").to_path_buf(),
            analysis: Analysis::new(
                vec![
                    2., 2., 2., 2., 2., 2., 2., 2., 2., 2., 2., 2., 2., 2., 2., 2., 0., 1., 1., 1.,
                    1., 1., 1.,
                ],
                FeaturesVersion::LATEST,
            )
            .unwrap(),
            ..Default::default()
        };
        let mut songs = vec![
            &first_song,
            &third_song,
            &first_song_dupe,
            &second_song,
            &fourth_song,
        ];
        let songs = song_to_song(&[&first_song], &mut songs, BuiltinMetric::Euclidean)
            .unwrap()
            .collect::<Vec<_>>();
        assert_eq!(
            songs,
            vec![
                &first_song,
                &first_song_dupe,
                &second_song,
                &third_song,
                &fourth_song,
            ],
        );

        let first_song = CustomSong {
            bliss_song: first_song,
            something: true,
        };
        let second_song = CustomSong {
            bliss_song: second_song,
            something: true,
        };
        let first_song_dupe = CustomSong {
            bliss_song: first_song_dupe,
            something: true,
        };
        let third_song = CustomSong {
            bliss_song: third_song,
            something: true,
        };
        let fourth_song = CustomSong {
            bliss_song: fourth_song,
            something: true,
        };

        let mut songs: Vec<&CustomSong> = vec![
            &first_song,
            &first_song_dupe,
            &third_song,
            &fourth_song,
            &second_song,
        ];

        let songs = song_to_song(&[&first_song], &mut songs, BuiltinMetric::Euclidean)
            .unwrap()
            .collect::<Vec<_>>();

        assert_eq!(
            songs,
            vec![
                &first_song,
                &first_song_dupe,
                &second_song,
                &third_song,
                &fourth_song,
            ],
        );
    }

    #[test]
    fn test_tuned_distance() {
        for &features_version in &[FeaturesVersion::Version1, FeaturesVersion::Version2] {
            let first_analysis =
                Analysis::new(vec![1.; features_version.feature_count()], features_version)
                    .unwrap();
            let second_analysis =
                Analysis::new(vec![2.; features_version.feature_count()], features_version)
                    .unwrap();

            let tuned_distance = BuiltinMetric::Tuned
                .get_fitted_metric(&[&first_analysis])
                .unwrap();
            let expected = mahalanobis_distance(
                &first_analysis.as_arr1(),
                &second_analysis.as_arr1(),
                &first_analysis.features_version.feature_weights(),
            );

            let not_expected =
                euclidean_distance(&first_analysis.as_arr1(), &second_analysis.as_arr1());

            assert_eq!(tuned_distance.distance(&second_analysis), expected);
            assert!(not_expected != tuned_distance.distance(&second_analysis));
        }
    }

    #[test]
    fn test_tuned_distance_error() {
        let first_analysis = Analysis::new(
            vec![1.; FeaturesVersion::Version1.feature_count()],
            FeaturesVersion::Version1,
        )
        .unwrap();
        let second_analysis = Analysis::new(
            vec![2.; FeaturesVersion::LATEST.feature_count()],
            FeaturesVersion::LATEST,
        )
        .unwrap();

        assert!(BuiltinMetric::Tuned
            .get_fitted_metric(&[&first_analysis, &second_analysis])
            .err()
            .unwrap()
            .to_string()
            .contains(
                "cannot compare songs with different features version: Version2 and Version1"
            ));
    }

    #[test]
    fn test_sort_closest_to_songs() {
        let first_song = Song {
            path: Path::new("path-to-first").to_path_buf(),
            analysis: Analysis::new(
                vec![
                    1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1.,
                    1., 1., 1.,
                ],
                FeaturesVersion::LATEST,
            )
            .unwrap(),
            ..Default::default()
        };
        let first_song_dupe = Song {
            path: Path::new("path-to-dupe").to_path_buf(),
            analysis: Analysis::new(
                vec![
                    1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1.,
                    1., 1., 1.,
                ],
                FeaturesVersion::LATEST,
            )
            .unwrap(),
            ..Default::default()
        };

        let second_song = Song {
            path: Path::new("path-to-second").to_path_buf(),
            analysis: Analysis::new(
                vec![
                    2., 2., 2., 2., 2., 2., 2., 2., 2., 2., 2., 2., 2., 2., 2., 2., 1.9, 1., 1.,
                    1., 1., 1., 1.,
                ],
                FeaturesVersion::LATEST,
            )
            .unwrap(),
            ..Default::default()
        };
        let third_song = Song {
            path: Path::new("path-to-third").to_path_buf(),
            analysis: Analysis::new(
                vec![
                    2., 2., 2., 2., 2., 2., 2., 2., 2., 2., 2., 2., 2., 2., 2., 2., 2.5, 1., 1.,
                    1., 1., 1., 1.,
                ],
                FeaturesVersion::LATEST,
            )
            .unwrap(),
            ..Default::default()
        };
        let fourth_song = Song {
            path: Path::new("path-to-fourth").to_path_buf(),
            analysis: Analysis::new(
                vec![
                    2., 2., 2., 2., 2., 2., 2., 2., 2., 2., 2., 2., 2., 2., 2., 2., 0., 1., 1., 1.,
                    1., 1., 1.,
                ],
                FeaturesVersion::LATEST,
            )
            .unwrap(),
            ..Default::default()
        };
        let fifth_song = Song {
            path: Path::new("path-to-fifth").to_path_buf(),
            analysis: Analysis::new(
                vec![
                    2., 2., 2., 2., 2., 2., 2., 2., 2., 2., 2., 2., 2., 2., 2., 2., 0., 1., 1., 1.,
                    1., 1., 1.,
                ],
                FeaturesVersion::LATEST,
            )
            .unwrap(),
            ..Default::default()
        };

        let songs = [
            &fifth_song,
            &fourth_song,
            &first_song,
            &first_song_dupe,
            &second_song,
            &third_song,
        ];
        let playlist: Vec<_> = closest_to_songs(&[&first_song], &songs, BuiltinMetric::Euclidean)
            .unwrap()
            .collect();
        assert_eq!(
            playlist,
            [
                &first_song,
                &first_song_dupe,
                &second_song,
                &fifth_song,
                &fourth_song,
                &third_song
            ],
        );

        let first_song = CustomSong {
            bliss_song: first_song,
            something: true,
        };
        let second_song = CustomSong {
            bliss_song: second_song,
            something: true,
        };
        let first_song_dupe = CustomSong {
            bliss_song: first_song_dupe,
            something: true,
        };
        let third_song = CustomSong {
            bliss_song: third_song,
            something: true,
        };
        let fourth_song = CustomSong {
            bliss_song: fourth_song,
            something: true,
        };

        let fifth_song = CustomSong {
            bliss_song: fifth_song,
            something: true,
        };

        let mut songs = [
            &second_song,
            &first_song,
            &fourth_song,
            &first_song_dupe,
            &third_song,
            &fifth_song,
        ];

        let playlist: Vec<_> =
            closest_to_songs(&[&first_song], &mut songs, BuiltinMetric::Euclidean)
                .unwrap()
                .collect();

        assert_eq!(
            playlist,
            [
                &first_song,
                &first_song_dupe,
                &second_song,
                &fourth_song,
                &fifth_song,
                &third_song
            ],
        );
    }

    #[test]
    fn test_mahalanobis_distance() {
        let a = arr1(&[
            1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 0.,
        ]);
        let b = arr1(&[
            1., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 1., 0., 0., 0.,
        ]);
        let m = Array2::eye(FeaturesVersion::Version1.feature_count())
            * arr1(&[
                1., 1., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0.,
            ]);

        assert_eq!(mahalanobis_distance(&a, &b, &m), 1.);
    }

    #[test]
    fn test_mahalanobis_distance_with_songs() {
        let first_song = Song {
            path: Path::new("path-to-first").to_path_buf(),
            analysis: Analysis::new(
                vec![
                    1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1.,
                    1., 1., 1.,
                ],
                FeaturesVersion::LATEST,
            )
            .unwrap(),
            ..Default::default()
        };
        let second_song = Song {
            path: Path::new("path-to-second").to_path_buf(),
            analysis: Analysis::new(
                vec![
                    1.5, 5., 6., 5., 6., 6., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1.,
                    1., 1., 1., 1.,
                ],
                FeaturesVersion::LATEST,
            )
            .unwrap(),
            ..Default::default()
        };
        let third_song = Song {
            path: Path::new("path-to-third").to_path_buf(),
            analysis: Analysis::new(
                vec![
                    5., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1.,
                    1., 1., 1.,
                ],
                FeaturesVersion::LATEST,
            )
            .unwrap(),
            ..Default::default()
        };
        let m = Array2::eye(NUMBER_FEATURES)
            * arr1(&[
                1.0, 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0.,
                0., 0., 0.,
            ]);

        let playlist = closest_to_songs(
            &[first_song.clone()],
            &[third_song.clone(), second_song.clone()],
            BuiltinMetric::Weighted(m),
        )
        .unwrap()
        .collect::<Vec<_>>();
        assert_eq!(playlist, vec![second_song, third_song,]);
    }

    #[test]
    fn test_euclidean_distance() {
        let a = arr1(&[
            1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 0.,
        ]);
        let b = arr1(&[
            0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 1., 0., 0., 0.,
        ]);
        assert_eq!(euclidean_distance(&a, &b), 4.242640687119285);

        let a = arr1(&[0.5; 20]);
        let b = arr1(&[0.5; 20]);
        assert_eq!(euclidean_distance(&a, &b), 0.);
        assert_eq!(euclidean_distance(&a, &b), 0.);
    }

    #[test]
    fn test_cosine_distance() {
        let a = arr1(&[
            1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 0.,
        ]);
        let b = arr1(&[
            0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 1., 0., 0., 0.,
        ]);
        assert_eq!(cosine_distance(&a, &b), 0.7705842661294382);

        let a = arr1(&[0.5; 20]);
        let b = arr1(&[0.5; 20]);
        assert_eq!(cosine_distance(&a, &b), 0.);
        assert_eq!(cosine_distance(&a, &b), 0.);
    }

    #[test]
    fn test_closest_to_group() {
        for version in vec![FeaturesVersion::Version1, FeaturesVersion::Version2] {
            let first_song = Song {
                path: Path::new("path-to-first").to_path_buf(),
                analysis: Analysis::new(vec![0.; version.feature_count()], version).unwrap(),
                album: Some(String::from("Album")),
                artist: Some(String::from("Artist")),
                track_number: Some(1),
                disc_number: Some(1),
                ..Default::default()
            };
            let second_song = Song {
                path: Path::new("path-to-third").to_path_buf(),
                analysis: Analysis::new(vec![10.; version.feature_count()].to_vec(), version)
                    .unwrap(),
                album: Some(String::from("Album")),
                artist: Some(String::from("Another Artist")),
                track_number: Some(2),
                disc_number: Some(1),
                ..Default::default()
            };

            let first_song_other_album_disc_1 = Song {
                path: Path::new("path-to-second-2").to_path_buf(),
                analysis: Analysis::new(vec![0.15; version.feature_count()].to_vec(), version)
                    .unwrap(),
                album: Some(String::from("Another Album")),
                artist: Some(String::from("Artist")),
                track_number: Some(1),
                disc_number: Some(1),
                ..Default::default()
            };
            let second_song_other_album_disc_1 = Song {
                path: Path::new("path-to-second").to_path_buf(),
                analysis: Analysis::new(vec![0.1; version.feature_count()].to_vec(), version)
                    .unwrap(),
                album: Some(String::from("Another Album")),
                artist: Some(String::from("Artist")),
                track_number: Some(2),
                disc_number: Some(1),
                ..Default::default()
            };
            let first_song_other_album_disc_2 = Song {
                path: Path::new("path-to-fourth").to_path_buf(),
                analysis: Analysis::new(vec![20.; version.feature_count()].to_vec(), version)
                    .unwrap(),
                album: Some(String::from("Another Album")),
                artist: Some(String::from("Another Artist")),
                track_number: Some(1),
                disc_number: Some(2),
                ..Default::default()
            };
            let second_song_other_album_disc_2 = Song {
                path: Path::new("path-to-fourth").to_path_buf(),
                analysis: Analysis::new(vec![20.; version.feature_count()].to_vec(), version)
                    .unwrap(),
                album: Some(String::from("Another Album")),
                artist: Some(String::from("Another Artist")),
                track_number: Some(4),
                disc_number: Some(2),
                ..Default::default()
            };

            let song_no_album = Song {
                path: Path::new("path-to-fifth").to_path_buf(),
                analysis: Analysis::new(vec![40.; version.feature_count()].to_vec(), version)
                    .unwrap(),
                artist: Some(String::from("Third Artist")),
                album: None,
                ..Default::default()
            };

            let pool = vec![
                first_song.to_owned(),
                second_song_other_album_disc_1.to_owned(),
                second_song_other_album_disc_2.to_owned(),
                second_song.to_owned(),
                first_song_other_album_disc_2.to_owned(),
                first_song_other_album_disc_1.to_owned(),
                song_no_album.to_owned(),
            ];
            let group = vec![first_song.to_owned(), second_song.to_owned()];
            assert_eq!(
                vec![
                    first_song.to_owned(),
                    second_song.to_owned(),
                    first_song_other_album_disc_1.to_owned(),
                    second_song_other_album_disc_1.to_owned(),
                    first_song_other_album_disc_2.to_owned(),
                    second_song_other_album_disc_2.to_owned(),
                ],
                closest_album_to_group(group, pool.to_owned()).unwrap(),
            );

            let first_song = CustomSong {
                bliss_song: first_song,
                something: true,
            };
            let second_song = CustomSong {
                bliss_song: second_song,
                something: true,
            };

            let first_song_other_album_disc_1 = CustomSong {
                bliss_song: first_song_other_album_disc_1,
                something: true,
            };
            let second_song_other_album_disc_1 = CustomSong {
                bliss_song: second_song_other_album_disc_1,
                something: true,
            };
            let first_song_other_album_disc_2 = CustomSong {
                bliss_song: first_song_other_album_disc_2,
                something: true,
            };
            let second_song_other_album_disc_2 = CustomSong {
                bliss_song: second_song_other_album_disc_2,
                something: true,
            };
            let song_no_album = CustomSong {
                bliss_song: song_no_album,
                something: true,
            };

            let pool = vec![
                first_song.to_owned(),
                second_song_other_album_disc_2.to_owned(),
                second_song_other_album_disc_1.to_owned(),
                second_song.to_owned(),
                first_song_other_album_disc_2.to_owned(),
                first_song_other_album_disc_1.to_owned(),
                song_no_album.to_owned(),
            ];
            let group = vec![first_song.to_owned(), second_song.to_owned()];
            assert_eq!(
                vec![
                    first_song.to_owned(),
                    second_song.to_owned(),
                    first_song_other_album_disc_1.to_owned(),
                    second_song_other_album_disc_1.to_owned(),
                    first_song_other_album_disc_2.to_owned(),
                    second_song_other_album_disc_2.to_owned(),
                ],
                closest_album_to_group(group, pool.to_owned()).unwrap(),
            );
        }
    }

    // This test case is non-deterministic and could fail in rare cases.
    #[test]
    fn test_forest_options() {
        // These songs contains analysis of actual music. Recordings of Mozart's piano concerto no.
        // 19, Mozart's piano concerto no. 23, and tracks Miles Davis' "Kind Of Blue".
        let mozart_piano_19 = [
            Song {
                path: Path::new("path-to-first").to_path_buf(),
                analysis: Analysis::new(
                    vec![
                        0.5522649,
                        -0.8664422,
                        -0.81236243,
                        -0.9475107,
                        -0.76129013,
                        -0.90520144,
                        -0.8474938,
                        -0.8924977,
                        0.4956385,
                        0.5076021,
                        -0.5037869,
                        -0.61038315,
                        -0.47157913,
                        -0.48194122,
                        -0.36397678,
                        -0.6443357,
                        -0.9713509,
                        -0.9781786,
                        -0.98285836,
                        -0.983834,
                        -0.983834,
                        -0.983834,
                        -0.983834,
                    ],
                    FeaturesVersion::LATEST,
                )
                .unwrap(),
                ..Default::default()
            },
            Song {
                path: Path::new("path-to-second").to_path_buf(),
                analysis: Analysis::new(
                    vec![
                        0.28091776,
                        -0.86352056,
                        -0.8175835,
                        -0.9497457,
                        -0.77833027,
                        -0.91656536,
                        -0.8477104,
                        -0.889485,
                        0.41879785,
                        0.45311546,
                        -0.6252063,
                        -0.6838323,
                        -0.5326821,
                        -0.63320035,
                        -0.5573063,
                        -0.7433087,
                        -0.9815542,
                        -0.98570454,
                        -0.98824924,
                        -0.9903612,
                        -0.9903612,
                        -0.9903612,
                        -0.9903612,
                    ],
                    FeaturesVersion::LATEST,
                )
                .unwrap(),
                ..Default::default()
            },
            Song {
                path: Path::new("path-to-third").to_path_buf(),
                analysis: Analysis::new(
                    vec![
                        0.5978223,
                        -0.84076107,
                        -0.7841455,
                        -0.886415,
                        -0.72486377,
                        -0.8015111,
                        -0.79157853,
                        -0.7739525,
                        0.517207,
                        0.535398,
                        -0.30007458,
                        -0.3972137,
                        -0.41319674,
                        -0.40709,
                        -0.32283908,
                        -0.5261506,
                        -0.9656949,
                        -0.9715169,
                        -0.97524375,
                        -0.9756616,
                        -0.9756616,
                        -0.9756616,
                        -0.9756616,
                    ],
                    FeaturesVersion::LATEST,
                )
                .unwrap(),
                ..Default::default()
            },
        ];

        let kind_of_blue = [
            Song {
                path: Path::new("path-to-fourth").to_path_buf(),
                analysis: Analysis::new(
                    vec![
                        0.35871255,
                        -0.8679545,
                        -0.6833263,
                        -0.87800264,
                        -0.7235142,
                        -0.73546195,
                        -0.48577756,
                        -0.7732977,
                        0.51237035,
                        0.5379869,
                        -0.00649637,
                        -0.534671,
                        -0.5743973,
                        -0.5706258,
                        -0.43162197,
                        -0.6356183,
                        -0.97918683,
                        -0.98091763,
                        -0.9845511,
                        -0.98359185,
                        -0.98359185,
                        -0.98359185,
                        -0.98359185,
                    ],
                    FeaturesVersion::LATEST,
                )
                .unwrap(),
                ..Default::default()
            },
            Song {
                path: Path::new("path-to-fifth").to_path_buf(),
                analysis: Analysis::new(
                    vec![
                        0.2806753,
                        -0.85013694,
                        -0.66921043,
                        -0.8938313,
                        -0.6848732,
                        -0.75377,
                        -0.48747814,
                        -0.793482,
                        0.44880342,
                        0.461563,
                        -0.115760505,
                        -0.535959,
                        -0.5749081,
                        -0.55055845,
                        -0.37976396,
                        -0.538705,
                        -0.97972554,
                        -0.97890633,
                        -0.98290455,
                        -0.98231846,
                        -0.98231846,
                        -0.98231846,
                        -0.98231846,
                    ],
                    FeaturesVersion::LATEST,
                )
                .unwrap(),
                ..Default::default()
            },
            Song {
                path: Path::new("path-to-sixth").to_path_buf(),
                analysis: Analysis::new(
                    vec![
                        0.1545173,
                        -0.8991263,
                        -0.79770947,
                        -0.87425447,
                        -0.77811325,
                        -0.71051484,
                        -0.7369138,
                        -0.8515074,
                        0.387398,
                        0.42035806,
                        -0.30229717,
                        -0.624056,
                        -0.6458885,
                        -0.66208386,
                        -0.5866134,
                        -0.7613628,
                        -0.98656195,
                        -0.98821944,
                        -0.99072844,
                        -0.98729765,
                        -0.98729765,
                        -0.98729765,
                        -0.98729765,
                    ],
                    FeaturesVersion::LATEST,
                )
                .unwrap(),
                ..Default::default()
            },
            Song {
                path: Path::new("path-to-seventh").to_path_buf(),
                analysis: Analysis::new(
                    vec![
                        0.3853314,
                        -0.8475499,
                        -0.64330614,
                        -0.85917395,
                        -0.6624141,
                        -0.6356613,
                        -0.40988427,
                        -0.7480691,
                        0.45981812,
                        0.47096932,
                        -0.19245929,
                        -0.5228787,
                        -0.42246288,
                        -0.52656835,
                        -0.45702273,
                        -0.569838,
                        -0.97620565,
                        -0.97741324,
                        -0.97741324,
                        -0.97741324,
                        -0.97741324,
                        -0.9776932,
                        -0.98088175,
                    ],
                    FeaturesVersion::LATEST,
                )
                .unwrap(),
                ..Default::default()
            },
            Song {
                path: Path::new("path-to-eight").to_path_buf(),
                analysis: Analysis::new(
                    vec![
                        0.18926656,
                        -0.86667925,
                        -0.7294189,
                        -0.856192,
                        -0.7180501,
                        -0.66697484,
                        -0.6093149,
                        -0.82118326,
                        0.3888924,
                        0.42430043,
                        -0.4414854,
                        -0.6957753,
                        -0.7092425,
                        -0.68237424,
                        -0.55543846,
                        -0.77678657,
                        -0.98610276,
                        -0.98707336,
                        -0.99165493,
                        -0.99011236,
                        -0.99011236,
                        -0.99011236,
                        -0.99011236,
                    ],
                    FeaturesVersion::LATEST,
                )
                .unwrap(),
                ..Default::default()
            },
        ];

        let mozart_piano_23 = [
            Song {
                path: Path::new("path-to-ninth").to_path_buf(),
                analysis: Analysis::new(
                    vec![
                        0.38328362,
                        -0.8752751,
                        -0.8165319,
                        -0.948534,
                        -0.77668643,
                        -0.9051969,
                        -0.8473458,
                        -0.88643366,
                        0.49641085,
                        0.5132351,
                        -0.41367024,
                        -0.5279201,
                        -0.46787983,
                        -0.49218357,
                        -0.42164963,
                        -0.6597451,
                        -0.97317076,
                        -0.9800342,
                        -0.9832096,
                        -0.98385316,
                        -0.98385316,
                        -0.98385316,
                        -0.98385316,
                    ],
                    FeaturesVersion::LATEST,
                )
                .unwrap(),
                ..Default::default()
            },
            Song {
                path: Path::new("path-to-tenth").to_path_buf(),
                analysis: Analysis::new(
                    vec![
                        0.4301988,
                        -0.89864063,
                        -0.84993315,
                        -0.9518692,
                        -0.8329567,
                        -0.9293889,
                        -0.8605237,
                        -0.8901016,
                        0.35011983,
                        0.3822446,
                        -0.6384951,
                        -0.7537949,
                        -0.5867439,
                        -0.57371,
                        -0.5662942,
                        -0.76130676,
                        -0.9845436,
                        -0.9833387,
                        -0.9902381,
                        -0.9905396,
                        -0.9905396,
                        -0.9905396,
                        -0.9905396,
                    ],
                    FeaturesVersion::LATEST,
                )
                .unwrap(),
                ..Default::default()
            },
            Song {
                path: Path::new("path-to-eleventh").to_path_buf(),
                analysis: Analysis::new(
                    vec![
                        0.42334664,
                        -0.8632808,
                        -0.80268145,
                        -0.91918564,
                        -0.7522441,
                        -0.8721291,
                        -0.81877685,
                        -0.8166921,
                        0.53626525,
                        0.540933,
                        -0.34771818,
                        -0.45362264,
                        -0.35523874,
                        -0.4072432,
                        -0.25506926,
                        -0.553644,
                        -0.9624399,
                        -0.9706371,
                        -0.9753268,
                        -0.9764576,
                        -0.9764576,
                        -0.9764576,
                        -0.9764576,
                    ],
                    FeaturesVersion::LATEST,
                )
                .unwrap(),
                ..Default::default()
            },
        ];

        let mut songs: Vec<&Song> = mozart_piano_19
            .iter()
            .chain(kind_of_blue.iter())
            .chain(mozart_piano_23.iter())
            .collect();

        // We train the algorithm on one of the Mozart concertos, and the expectation is that the
        // tracks from the Miles Davis record will end up last.
        let opts = ForestOptions {
            n_trees: 1000,
            sample_size: 200,
            max_tree_depth: None,
            extension_level: 10,
        };
        let playlist: Vec<_> = closest_to_songs(
            &mozart_piano_19.iter().collect::<Vec<&Song>>(),
            &mut songs,
            BuiltinMetric::Forest(opts),
        )
        .unwrap()
        .collect();
        for e in &kind_of_blue {
            assert!(playlist[playlist.len() - 5..].contains(&e));
        }
    }

    #[test]
    fn test_variance_based_weight_matrix_error_for_single_seed() {
        let seed = arr1(&[1.0_f32, 2.0, 3.0]);
        assert_eq!(
            variance_based_weight_matrix(&[seed]),
            Err(BlissError::ProviderError(String::from(
                "seeds must contain more than one element",
            ))),
        );
    }

    #[test]
    fn test_variance_based_weight_matrix_stable_vs_variable() {
        // Dimensions 0 and 2 are identical across all seeds (zero variance) →
        // should receive the highest weights. Dimension 1 swings wildly →
        // should receive an almost-zero weight.
        let seed1 = arr1(&[1.0_f32, 0.0, 1.0]);
        let seed2 = arr1(&[1.0_f32, 100.0, 1.0]);
        let seed3 = arr1(&[1.0_f32, 200.0, 1.0]);
        let m = variance_based_weight_matrix(&[seed1, seed2, seed3]).unwrap();

        assert_eq!(m.shape(), &[3, 3]);

        // stable dimensions outweigh the variable one
        assert!(m[[0, 0]] > m[[1, 1]]);
        assert!(m[[2, 2]] > m[[1, 1]]);

        // off-diagonal entries are zero (diagonal matrix)
        assert_eq!(m[[0, 1]], 0.0);
        assert_eq!(m[[0, 2]], 0.0);
        assert_eq!(m[[1, 0]], 0.0);
        assert_eq!(m[[1, 2]], 0.0);
        assert_eq!(m[[2, 0]], 0.0);
        assert_eq!(m[[2, 1]], 0.0);
    }

    #[test]
    fn test_variance_based_weight_matrix_weights_sum() {
        // The diagonal entries must sum to n (the number of dimensions) so that
        // the overall distance scale is preserved relative to the identity matrix.
        let seed1 = arr1(&[1.0_f32, 0.0, 1.0]);
        let seed2 = arr1(&[1.0_f32, 100.0, 1.0]);
        let seed3 = arr1(&[1.0_f32, 200.0, 1.0]);
        let m = variance_based_weight_matrix(&[seed1, seed2, seed3]).unwrap();
        let n = 3_f32;
        let diagonal_sum = m[[0, 0]] + m[[1, 1]] + m[[2, 2]];
        assert!((diagonal_sum - n).abs() < 1e-4);
    }

    #[test]
    fn test_variance_based_weight_matrix_identical_seeds() {
        // When all seeds are identical every dimension has zero variance.
        // The epsilon guard kicks in equally for all of them, so all weights
        // must normalize to 1.0 each.
        let seed1 = arr1(&[1.0_f32, 2.0, 3.0]);
        let seed2 = arr1(&[1.0_f32, 2.0, 3.0]);
        let seed3 = arr1(&[1.0_f32, 2.0, 3.0]);
        let m = variance_based_weight_matrix(&[seed1, seed2, seed3]).unwrap();
        assert!((m[[0, 0]] - 1.0_f32).abs() < 1e-4);
        assert!((m[[1, 1]] - 1.0_f32).abs() < 1e-4);
        assert!((m[[2, 2]] - 1.0_f32).abs() < 1e-4);
    }

    #[test]
    fn test_variance_based_weight_matrix_two_seeds_minimum() {
        // Two seeds is the minimum allowed. The result must be Some and obey
        // the same ordering invariants as larger seed sets.
        let seed1 = arr1(&[0.0_f32, 50.0]);
        let seed2 = arr1(&[0.0_f32, 150.0]);
        let m = variance_based_weight_matrix(&[seed1, seed2]).unwrap();
        assert_eq!(m.shape(), &[2, 2]);
        // dim 0 is stable, dim 1 varies a lot
        assert!(m[[0, 0]] > m[[1, 1]]);
    }

    #[test]
    fn test_variance_based_weight_matrix_mismatched_dimensions() {
        // Seeds of different lengths cannot form a meaningful weight matrix;
        // the function must return an error rather than panicking.
        let seed1 = arr1(&[1.0_f32, 2.0, 3.0]);
        let seed2 = arr1(&[1.0_f32, 2.0]); // one dimension short
        assert_eq!(
            variance_based_weight_matrix(&[seed1, seed2]),
            Err(BlissError::ProviderError(String::from(
                "all seed feature vectors must have the same length",
            ))),
        );
    }

    #[test]
    fn test_variance_based_weight_matrix_empty_feature_vectors() {
        // Zero-length feature vectors have no meaningful variance;
        // the function must return an error rather than producing a 0×0 matrix
        // with a NaN normalization step.
        let seed1: Array1<f32> = arr1(&[]);
        let seed2: Array1<f32> = arr1(&[]);
        assert_eq!(
            variance_based_weight_matrix(&[seed1, seed2]),
            Err(BlissError::ProviderError(String::from(
                "seed feature vectors must not be empty",
            ))),
        );
    }

    #[test]
    fn test_fitted_metric_error_obsolete_forest() {
        let opts = ForestOptions {
            n_trees: 1000,
            sample_size: 200,
            max_tree_depth: None,
            extension_level: 10,
        };

        let metric = BuiltinMetric::Forest(opts);

        let analysis = Analysis::new(
            vec![0.; FeaturesVersion::Version1.feature_count()],
            FeaturesVersion::Version1,
        )
        .unwrap();

        assert!(metric
            .get_fitted_metric(&[&analysis])
            .err()
            .unwrap()
            .to_string()
            .contains("forest distance can only be used with the latest features version"));
    }

    #[test]
    fn test_fitted_metric_error_forest_options() {
        let opts = ForestOptions {
            n_trees: 1000,
            sample_size: 200,
            max_tree_depth: None,
            extension_level: 50,
        };

        let metric = BuiltinMetric::Forest(opts);

        let analysis = Analysis::new(
            vec![0.; FeaturesVersion::Version2.feature_count()],
            FeaturesVersion::Version2,
        )
        .unwrap();
        assert!(metric
            .get_fitted_metric(&[&analysis])
            .err()
            .unwrap()
            .to_string()
            .contains("could not train the forest"));
    }

    #[test]
    fn test_fitted_metric_error_weighted() {
        let metric = BuiltinMetric::Weighted(Array2::eye(2));

        let analysis = Analysis::new(
            vec![0.; FeaturesVersion::Version2.feature_count()],
            FeaturesVersion::Version2,
        )
        .unwrap();

        assert!(metric
            .get_fitted_metric(&[&analysis])
            .err()
            .unwrap()
            .to_string()
            .contains("provided distance matrix size ((2, 2)) is different from input seeds"));
    }

    #[test]
    fn test_distance_fitted_metric() {
        let seed = Song {
            path: Path::new("seed").to_path_buf(),
            analysis: Analysis::new(
                vec![1.; FeaturesVersion::Version1.feature_count()],
                FeaturesVersion::Version1,
            )
            .unwrap(),
            ..Default::default()
        };

        let song = Song {
            path: Path::new("song").to_path_buf(),
            analysis: Analysis::new(
                vec![5.; FeaturesVersion::Version1.feature_count()],
                FeaturesVersion::Version1,
            )
            .unwrap(),
            ..Default::default()
        };

        let metric = FittedMetric::new(FeaturesVersion::Version1, move |x: &Analysis| {
            x.internal_analysis[0] + seed.analysis().internal_analysis[0]
        });
        assert_eq!(6., metric.distance(song));
    }

    #[test]
    fn test_sort_by_version_mismatch() {
        let first_analysis = Analysis::new(
            vec![0.; FeaturesVersion::Version1.feature_count()],
            FeaturesVersion::Version1,
        )
        .unwrap();

        let second_analysis = Analysis::new(
            vec![0.; FeaturesVersion::Version2.feature_count()],
            FeaturesVersion::Version2,
        )
        .unwrap();

        assert!(closest_to_songs(
            &[&first_analysis],
            &[&second_analysis],
            BuiltinMetric::Euclidean,
        )
        .err()
        .unwrap()
        .to_string()
        .contains("cannot compare songs with different features version"));

        assert!(song_to_song(
            &[&first_analysis],
            &[&second_analysis],
            BuiltinMetric::Euclidean,
        )
        .err()
        .unwrap()
        .to_string()
        .contains("cannot compare songs with different features version"));
    }

    #[test]
    fn test_song_to_song_empty_seeds() {
        let candidate_song = Song {
            path: Path::new("seed").to_path_buf(),
            analysis: Analysis::new(
                vec![1.; FeaturesVersion::Version1.feature_count()],
                FeaturesVersion::Version1,
            )
            .unwrap(),
            ..Default::default()
        };

        assert!(
            song_to_song(&[], &[candidate_song], BuiltinMetric::Euclidean)
                .err()
                .unwrap()
                .to_string()
                .contains("empty initial pool")
        );
    }

    struct TestMetric;

    impl Metric for TestMetric {
        fn get_fitted_metric(&self, seeds: &[&Analysis]) -> BlissResult<FittedMetric> {
            if seeds.len() < 2 {
                return Err(BlissError::ProviderError(String::from("test error")));
            }
            Ok(FittedMetric::new(FeaturesVersion::Version1, |_| 0.))
        }
    }

    #[test]
    #[should_panic = "test error"]
    fn test_song_to_song_panic_metric() {
        let song = Song {
            path: Path::new("seed").to_path_buf(),
            analysis: Analysis::new(
                vec![1.; FeaturesVersion::Version1.feature_count()],
                FeaturesVersion::Version1,
            )
            .unwrap(),
            ..Default::default()
        };

        let seeds = &[&song, &song];
        let candidate_songs = &[&song];
        let _ = song_to_song(seeds, candidate_songs, TestMetric)
            .unwrap()
            .collect::<Vec<_>>();
    }
}
