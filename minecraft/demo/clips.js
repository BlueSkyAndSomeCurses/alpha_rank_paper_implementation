// Matchups to film. `typical` accepts the most common tournament outcome, so a clip
// never shows a fluke. `speed` is playback speed.
const won = match => match.score === 1
const shared = match => match.golemKilled && match.golemDamage.every(damage => damage >= 10)
const survived = match => match.deaths.every(tick => tick === null)

export const CLIPS = [
  {
    id: 'pvp-1-guard-vs-rusher', mode: 'pvp', strategies: ['guard', 'rusher'], speed: 0.5, typical: won
  },
  {
    id: 'pvp-2-guard-vs-axer', mode: 'pvp', strategies: ['guard', 'axer'], speed: 0.5, typical: won
  },
  {
    id: 'pvp-3-guard-vs-archer', mode: 'pvp', strategies: ['guard', 'archer'], speed: 3, typical: match => match.score === 0.5
  },
  {
    id: 'pvp-4-rusher-vs-archer', mode: 'pvp', strategies: ['rusher', 'archer'], speed: 0.5, typical: won
  },
  {
    id: 'hunt-1-careful-careful', mode: 'hunt', strategies: ['careful', 'careful'], speed: 1, typical: match => shared(match) && survived(match)
  },
  {
    id: 'hunt-2-careful-follower', mode: 'hunt', strategies: ['careful', 'follower'], speed: 1, typical: match => shared(match) && survived(match)
  },
  {
    id: 'hunt-3-careful-forager', mode: 'hunt', strategies: ['careful', 'forager'], speed: 2, typical: match => !match.golemKilled && survived(match)
  },
  {
    id: 'hunt-4-brawler-brawler', mode: 'hunt', strategies: ['brawler', 'brawler'], speed: 0.5, typical: match => !match.golemKilled && match.deaths.every(tick => tick !== null)
  }
]

export const TACTICS = {
  guard: 'Shield up between hits',
  rusher: 'Sprints in, swings at full charge',
  axer: 'Heavy axe hits that disable shields',
  archer: 'Keeps away and shoots',
  careful: 'Attacks the golem, flees when hurt',
  follower: 'Helps once the partner attacks',
  forager: 'Only hunts pigs',
  brawler: 'Fights the golem to the death'
}
