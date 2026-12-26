# Maintainer: plmhyuuri <hung020121@gmail.com>

pkgname=organizing-files-is-fun
pkgver=1.0.0
pkgrel=1
pkgdesc="Local-first CLI for organizing study files with rules and a lightweight classifier"
arch=('any')
url="https://github.com/plmhyuuri/organizing-files-is-fun"
license=('MIT')
depends=(
  'python'
  'python-docx'
  'python-openpyxl'
  'python-pptx'
  'python-scikit-learn'
  'python-joblib'
  'python-numpy'
)
optdepends=('python-pymupdf: PDF text extraction')
makedepends=('python-build' 'python-installer' 'python-wheel' 'python-setuptools')
checkdepends=('python-pytest' 'python-pymupdf')
source=("$pkgname-$pkgver.tar.gz::https://github.com/plmhyuuri/organizing-files-is-fun/archive/refs/tags/v$pkgver.tar.gz")
sha256sums=('67bfbf76d2832a02149122174daf9bdd33eb3d4947d8e902c357470bcd5c203d')

build() {
  cd "$pkgname-$pkgver"
  python -m build --wheel --no-isolation
}

check() {
  cd "$pkgname-$pkgver"
  python -m pytest -q -p no:cacheprovider
}

package() {
  cd "$pkgname-$pkgver"
  python -m installer --destdir="$pkgdir" --compile-bytecode=2 dist/*.whl
  install -Dm644 LICENSE "$pkgdir/usr/share/licenses/$pkgname/LICENSE"
}
